"""Append-only dataset lineage: register extra samples for a future epoch.

A run keeps one authoritative lineage register inside its workspace. Every
revision is an immutable v1 dataset bundle; a revision may only *add* sample
IDs that are new relative to its parent. The effective epoch states which
epoch starts using the revision. The epoch currently in progress never
changes, so its remaining windows keep their original data order.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from pathlib import Path
import shutil
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Any
from collections.abc import Iterator, Mapping

from ..codec import (
    atomic_write, decode, digest, encoded, expect_digest, fields, fsync_directory,
    integer, limited_read, name, object_digest, write_new,
)
from ..errors import Conflict, Corrupt, Invalid
from .dataset import Dataset, DatasetIdentity, MANIFEST, RECORDS, open_dataset

if TYPE_CHECKING:
    from .plan import Cursor
    from ..checkpoint.store import SnapshotStore

LINEAGE_NAME = "lineage.v1.json"
LINEAGE_LOCK = ".lineage.lock"
BUNDLES = "datasets"
LINEAGE_ORDER = "append-only-v1"


def _bundle_name(value: str) -> str:
    parts = tuple(value.split("/"))
    if len(parts) != 2 or parts[0] != BUNDLES:
        raise Invalid("revision bundle must live inside the workspace datasets directory")
    expect_digest(parts[1], "revision bundle directory")
    return value


@dataclass(frozen=True, slots=True)
class DatasetRevision:
    sequence: int
    fingerprint: str
    parent_fingerprint: str | None
    effective_epoch: int
    label: str
    records_sha256: str
    width: int
    count: int
    bundle: str

    def __post_init__(self) -> None:
        integer(self.sequence, "revision sequence", 0)
        expect_digest(self.fingerprint, "revision identity")
        if self.parent_fingerprint is not None:
            expect_digest(self.parent_fingerprint, "parent revision identity")
        integer(self.effective_epoch, "effective epoch", 0)
        name(self.label, "revision label")
        expect_digest(self.records_sha256, "revision records checksum")
        integer(self.width, "revision feature width", 1)
        integer(self.count, "revision record count", 1)
        _bundle_name(self.bundle)

    @property
    def identity(self) -> DatasetIdentity:
        return DatasetIdentity(self.label, self.records_sha256, self.width, self.count)

    def to_v1(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence, "fingerprint": self.fingerprint,
            "parent": self.parent_fingerprint, "effective_epoch": self.effective_epoch,
            "identity": self.identity.to_v1(), "bundle": self.bundle,
        }

    @classmethod
    def from_v1(cls, value: Any) -> "DatasetRevision":
        raw = fields(
            value, ("sequence", "fingerprint", "parent", "effective_epoch", "identity", "bundle"),
            "dataset revision",
        )
        identity = DatasetIdentity.from_v1(raw["identity"])
        if identity.fingerprint != raw["fingerprint"]:
            raise Invalid("revision fingerprint disagrees with its dataset identity")
        return cls(
            raw["sequence"], raw["fingerprint"], raw["parent"], raw["effective_epoch"],
            identity.label, identity.records_sha256, identity.width, identity.count, raw["bundle"],
        )


@dataclass(frozen=True, slots=True)
class DataLineage:
    run_id: str
    base_fingerprint: str
    revisions: tuple[DatasetRevision, ...]

    def __post_init__(self) -> None:
        name(self.run_id, "lineage run ID")
        expect_digest(self.base_fingerprint, "lineage base identity")
        if not self.revisions:
            raise Invalid("lineage must contain its base revision")
        base = self.revisions[0]
        if base.sequence != 0 or base.parent_fingerprint is not None:
            raise Invalid("the base dataset revision has no parent and starts at sequence zero")
        if base.fingerprint != self.base_fingerprint or base.effective_epoch != 0:
            raise Invalid("the base revision must anchor the lineage at epoch zero")
        previous = self.base_fingerprint
        for index, revision in enumerate(self.revisions):
            if revision.sequence != index:
                raise Invalid("dataset revisions do not form one append-only chain")
            if index > 0 and revision.parent_fingerprint != previous:
                raise Invalid("dataset revisions do not form one append-only chain")
            previous = revision.fingerprint
        epochs = [revision.effective_epoch for revision in self.revisions]
        if epochs != sorted(epochs) or len(set(epochs)) != len(epochs):
            raise Invalid("each epoch may activate at most one dataset revision")

    @property
    def head(self) -> DatasetRevision:
        return self.revisions[-1]

    @property
    def fingerprints(self) -> tuple[str, ...]:
        return tuple(revision.fingerprint for revision in self.revisions)

    def revision_for(self, epoch: int) -> DatasetRevision:
        active = self.revisions[0]
        for revision in self.revisions:
            if revision.effective_epoch <= epoch:
                active = revision
            else:
                break
        return active

    def effective_at(self, cursor: Cursor) -> DatasetRevision:
        return self.revision_for(cursor.epoch)

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "order": LINEAGE_ORDER, "run_id": self.run_id,
            "base": self.base_fingerprint,
            "revisions": [revision.to_v1() for revision in self.revisions],
        }

    @classmethod
    def from_v1(cls, value: Any) -> "DataLineage":
        raw = fields(value, ("version", "order", "run_id", "base", "revisions"), "dataset lineage")
        integer(raw["version"], "lineage version", 1, 1)
        if raw["order"] != LINEAGE_ORDER:
            raise Invalid("unknown dataset lineage ordering contract")
        entries = raw["revisions"]
        if not isinstance(entries, list) or not entries:
            raise Invalid("dataset lineage must contain at least the base revision")
        revisions = tuple(DatasetRevision.from_v1(item) for item in entries)
        return cls(raw["run_id"], raw["base"], revisions)


class LineageStore:
    """Durable lineage register and the immutable revision bundles it owns."""

    def __init__(self, workspace: Path):
        self.root = workspace.resolve()
        self.path = self.root / LINEAGE_NAME
        self.bundles = self.root / BUNDLES
        self.lock_path = self.root / LINEAGE_LOCK

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def read(self) -> DataLineage | None:
        try:
            raw = limited_read(self.path, 8 * 1024 * 1024)
        except FileNotFoundError:
            return None
        try:
            return DataLineage.from_v1(decode(raw))
        except Invalid as exc:
            raise Corrupt(f"cannot decode dataset lineage: {exc}") from exc

    def _write(self, lineage: DataLineage) -> None:
        atomic_write(self.path, encoded(lineage.to_v1()))

    def _bundle_path(self, fingerprint: str) -> Path:
        return self.bundles / fingerprint

    def initialize(self, run_id: str, base: Dataset) -> DataLineage:
        """Create the register and copy the base dataset bundle into the workspace."""
        with self._locked():
            existing = self.read()
            if existing is not None:
                if existing.run_id != run_id or existing.base_fingerprint != base.identity.fingerprint:
                    raise Conflict("workspace lineage already belongs to a different run or dataset")
                return existing
            revision = self._admit_bundle(base, sequence=0, parent=None, effective_epoch=0)
            lineage = DataLineage(run_id, base.identity.fingerprint, (revision,))
            self._write(lineage)
            return lineage

    def append(
        self, run_id: str, candidate: Dataset, *, effective_epoch: int,
    ) -> DataLineage:
        """Register candidate as a new revision effective at ``effective_epoch``."""
        integer(effective_epoch, "effective epoch", 1)
        with self._locked():
            lineage = self.read()
            if lineage is None:
                raise Conflict("workspace has no dataset lineage; start a run before registering samples")
            if lineage.run_id != run_id:
                raise Conflict("lineage register belongs to a different run")
            parent = lineage.head
            parent_bundle = self._bundle_path(parent.fingerprint)
            if parent_bundle.exists():
                parent_dataset = open_dataset(parent_bundle)
            else:
                # The base revision bundle is always admitted at initialization,
                # so a missing directory means the workspace was tampered with.
                raise Corrupt(f"stored revision bundle is missing: {parent.fingerprint}")
            _ensure_append_only(parent_dataset, candidate, parent.fingerprint)
            if candidate.identity.fingerprint in lineage.fingerprints:
                raise Conflict("that dataset revision is already registered")
            if any(revision.effective_epoch == effective_epoch for revision in lineage.revisions):
                raise Conflict(f"a revision is already registered for epoch {effective_epoch}")
            if any(revision.effective_epoch > effective_epoch for revision in lineage.revisions):
                raise Conflict("a new revision cannot activate before an already registered revision")
            revision = self._admit_bundle(
                candidate, sequence=len(lineage.revisions),
                parent=parent.fingerprint, effective_epoch=effective_epoch,
            )
            updated = DataLineage(run_id, lineage.base_fingerprint, (*lineage.revisions, revision))
            self._write(updated)
            return updated

    def materialize_revision(
        self, dataset: Dataset, *, sequence: int, parent: str | None, effective_epoch: int,
    ) -> DatasetRevision:
        """Stage a revision bundle into this store without changing its register."""
        return self._admit_bundle(
            dataset, sequence=sequence, parent=parent, effective_epoch=effective_epoch,
        )

    def _admit_bundle(
        self, dataset: Dataset, *, sequence: int, parent: str | None, effective_epoch: int,
    ) -> DatasetRevision:
        fingerprint = dataset.identity.fingerprint
        target = self._bundle_path(fingerprint)
        if target.exists():
            recorded = open_dataset(target)
            if recorded.identity != dataset.identity:
                raise Corrupt("revision bundle path already exists with different contents")
        else:
            self._copy_bundle(dataset, target)
        revision = DatasetRevision(
            sequence, fingerprint, parent, effective_epoch, dataset.identity.label,
            dataset.identity.records_sha256, dataset.identity.width, dataset.identity.count,
            str(Path(BUNDLES) / fingerprint),
        )
        if revision.identity.fingerprint != fingerprint:
            raise Corrupt("copied revision bundle does not match its identity")
        return revision

    @staticmethod
    def _copy_bundle(dataset: Dataset, target: Path) -> None:
        # Reconstruct the bundle through the v1 record/manifest contract so its
        # checksum stays authoritative, then stage it into the workspace.
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = Path(mkdtemp(prefix=".lineage-", dir=target.parent))
        try:
            rows = bytearray()
            for sample in dataset.records.values():
                row = encoded(sample.to_json())
                rows.extend(row)
            identity = dataset.identity
            if digest(rows) != identity.records_sha256:
                raise Corrupt("dataset records do not round-trip their declared checksum")
            write_new(staged / RECORDS, rows)
            write_new(staged / MANIFEST, encoded(identity.to_v1()))
            fsync_directory(staged)
            staged.rename(target)
            fsync_directory(target.parent)
            opened = open_dataset(target)
            if opened.identity != dataset.identity:
                raise Corrupt("staged revision bundle does not match its declared identity")
        finally:
            if staged.exists():
                shutil.rmtree(staged)

    def open_revision(self, revision: DatasetRevision) -> Dataset:
        path = self._bundle_path(revision.fingerprint)
        dataset = open_dataset(path)
        if dataset.identity.fingerprint != revision.fingerprint:
            raise Corrupt("stored revision bundle does not match the lineage register")
        return dataset

    def open_history(self, lineage: DataLineage) -> "DatasetHistory":
        return DatasetHistory(lineage, {
            revision.fingerprint: self.open_revision(revision) for revision in lineage.revisions
        })

    def reconstruct_legacy(self, store: "SnapshotStore", base: Dataset) -> DataLineage:
        """Rebuild the register for a workspace written before lineage tracking."""
        with self._locked():
            existing = self.read()
            if existing is not None:
                return existing
            head = store.open()
            if head is None:
                raise Conflict("cannot reconstruct lineage without a committed snapshot")
            run_id = head.state.run_id
            fingerprints: list[str] = []
            for snapshot in store.list():
                receipt = snapshot.receipt
                fingerprint = (
                    snapshot.state.plan.dataset if receipt is None else (receipt.dataset or snapshot.state.plan.dataset)
                )
                if fingerprint not in fingerprints:
                    fingerprints.append(fingerprint)
            if fingerprints != [base.identity.fingerprint]:
                raise Corrupt(
                    "legacy workspace references dataset revisions that predate lineage tracking; "
                    "its revision bundles cannot be reconstructed"
                )
            revision = self._admit_bundle(base, sequence=0, parent=None, effective_epoch=0)
            lineage = DataLineage(run_id, base.identity.fingerprint, (revision,))
            self._write(lineage)
            return lineage


def _ensure_append_only(parent: Dataset, candidate: Dataset, parent_fingerprint: str) -> None:
    if parent.identity.fingerprint != parent_fingerprint:
        raise Corrupt("lineage parent revision does not match its stored bundle")
    if candidate.identity.width != parent.identity.width:
        raise Conflict("a dataset revision must keep the feature width of its parent")
    if candidate.identity.fingerprint == parent.identity.fingerprint:
        raise Conflict("the candidate dataset is identical to the current revision")
    parent_ids = set(parent.records)
    candidate_ids = set(candidate.records)
    added = candidate_ids - parent_ids
    removed = parent_ids - candidate_ids
    changed = tuple(
        sample_id for sample_id in sorted(parent_ids & candidate_ids)
        if candidate.records[sample_id] != parent.records[sample_id]
    )
    if changed:
        raise Conflict(
            f"replacing existing samples is not allowed; sample {changed[0]} would be modified"
        )
    if removed:
        raise Conflict(
            f"deleting samples is not allowed; {len(removed)} existing sample(s) would be removed"
        )
    if not added:
        raise Conflict("a revision must add at least one new sample")
    if len(candidate.records) != len(parent.records) + len(added):
        raise Conflict("a revision may only append new samples")
    if candidate.identity.count != len(candidate.records):
        raise Invalid("candidate manifest count disagrees with its records")


class DatasetHistory:
    """Every revision keyed by fingerprint, with cursor-based resolution."""

    def __init__(self, lineage: DataLineage, datasets: Mapping[str, Dataset]):
        if set(datasets) != set(lineage.fingerprints):
            raise Invalid("dataset history must contain every lineage revision")
        self.lineage = lineage
        self._datasets = dict(datasets)

    @property
    def fingerprints(self) -> tuple[str, ...]:
        return self.lineage.fingerprints

    def revision(self, fingerprint: str) -> Dataset:
        try:
            return self._datasets[fingerprint]
        except KeyError:
            raise Invalid(f"unknown dataset revision {fingerprint}") from None

    def at_cursor(self, cursor: Cursor) -> Dataset:
        return self.revision(self.lineage.effective_at(cursor).fingerprint)

    def at_epoch(self, epoch: int) -> Dataset:
        return self.revision(self.lineage.revision_for(epoch).fingerprint)

    @property
    def base(self) -> Dataset:
        return self._datasets[self.lineage.base_fingerprint]


def base_lineage(run_id: str, base: Dataset, revision: DatasetRevision) -> DataLineage:
    """Build the single-revision lineage a pre-lineage workspace implicitly had."""
    if revision.sequence != 0 or revision.parent_fingerprint is not None:
        raise Invalid("a reconstructed base lineage starts at revision zero without a parent")
    return DataLineage(run_id, base.identity.fingerprint, (revision,))


def lineage_digest(lineage: DataLineage) -> str:
    return object_digest(lineage.to_v1())
