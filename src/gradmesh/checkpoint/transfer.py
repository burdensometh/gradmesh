"""Portable exchange of one exactly selected v1 checkpoint lineage."""

from dataclasses import dataclass
from pathlib import Path
import shutil
from tempfile import mkdtemp
from typing import Any

from ..codec import (
    atomic_write, decode, digest, encoded, expect_digest, fields, fsync_directory,
    integer, limited_read, name, write_new,
)
from ..data.dataset import MANIFEST as DATASET_MANIFEST, RECORDS as DATASET_RECORDS, Dataset
from ..data.lineage import (
    LINEAGE_NAME, LineageStore, base_lineage, lineage_digest,
)
from ..errors import Conflict, Corrupt, Invalid
from .format import MAX_STATE_BYTES, META, RECEIPT, STATE, Snapshot, SnapshotRef
from .store import SnapshotStore

PACKAGE = "checkpoint-export.v1.json"


@dataclass(frozen=True, slots=True)
class PortableIndex:
    run_id: str
    dataset: str
    head: SnapshotRef
    group_floor: int
    object_count: int
    lineage_sha256: str
    revision_count: int

    def __post_init__(self) -> None:
        name(self.run_id, "export run ID")
        expect_digest(self.dataset, "export dataset identity")
        integer(self.group_floor, "export group floor")
        integer(self.object_count, "export object count", 1)
        expect_digest(self.lineage_sha256, "export lineage digest")
        integer(self.revision_count, "export revision count", 1)
        if self.object_count != self.head.generation + 1:
            raise Invalid("checkpoint object count disagrees with head generation")

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "run_id": self.run_id, "dataset": self.dataset, "head": self.head.to_json(),
            "group_floor": self.group_floor, "object_count": self.object_count,
            "lineage_sha256": self.lineage_sha256, "revision_count": self.revision_count,
        }

    @classmethod
    def read(cls, root: Path) -> "PortableIndex":
        try:
            raw = fields(
                decode(limited_read(root / PACKAGE, 65_536)),
                ("version", "run_id", "dataset", "head", "group_floor", "object_count",
                 "lineage_sha256", "revision_count"),
                "portable checkpoint index",
            )
            integer(raw["version"], "portable version", 1, 1)
            return cls(
                raw["run_id"], raw["dataset"], SnapshotRef.from_json(raw["head"]),
                raw["group_floor"], raw["object_count"], raw["lineage_sha256"], raw["revision_count"],
            )
        except (OSError, Invalid) as exc:
            raise Corrupt(f"cannot read portable checkpoint index: {exc}") from exc


def _copy_object(source: SnapshotStore, target: SnapshotStore, snapshot: Snapshot) -> None:
    directory = target.objects / snapshot.ref.digest
    if directory.exists():
        known = target.open(snapshot.ref)
        if known != snapshot:
            raise Corrupt(f"different object already exists at {snapshot.ref.digest}")
        return
    target.objects.mkdir(parents=True, exist_ok=True)
    scratch = Path(mkdtemp(prefix=".transfer-", dir=target.objects))
    expected = {META: snapshot.ref.digest, STATE: snapshot.manifest.state_digest}
    if snapshot.manifest.receipt_digest is not None:
        expected[RECEIPT] = snapshot.manifest.receipt_digest
    try:
        for filename, checksum in expected.items():
            original = source.objects / snapshot.ref.digest / filename
            size = 65_536 if filename == META else MAX_STATE_BYTES
            raw = limited_read(original, size)
            if digest(raw) != checksum:
                raise Corrupt(f"source changed while copying {filename}")
            write_new(scratch / filename, raw)
        fsync_directory(scratch)
        scratch.rename(directory)
        fsync_directory(target.objects)
        if target.open(snapshot.ref) != snapshot:
            raise Corrupt(f"transferred copy differs from source object {snapshot.ref.digest}")
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


def _visible_ref(source: SnapshotStore, target: int | None) -> SnapshotRef:
    current = source.head()
    if current is None:
        raise Invalid("cannot transfer an empty workspace")
    if target is None:
        return current
    integer(target, "export generation", 0, current.generation)
    while current.generation > target:
        parent = source.manifest(current).parent
        if parent is None:
            raise Corrupt("visible snapshot chain ended before the selected point")
        current = parent
    return current


def _copy_lineage(
    source: SnapshotStore, target: SnapshotStore, *, run_id: str,
    legacy_base: "Dataset | None" = None,
) -> tuple[str, int]:
    registry = LineageStore(source.root)
    lineage = registry.read()
    target_registry = LineageStore(target.root)
    if lineage is None:
        # A pre-lineage workspace is migrated into the export staging area only;
        # the read-only source workspace is never modified.
        if legacy_base is None:
            raise Corrupt(
                "export source has no dataset lineage register; provide its base dataset to reconstruct it"
            )
        observed = {
            snapshot.state.plan.dataset if snapshot.receipt is None
            else (snapshot.receipt.dataset or snapshot.state.plan.dataset)
            for snapshot in source.list()
        }
        if observed != {legacy_base.identity.fingerprint}:
            raise Corrupt(
                "legacy workspace references dataset revisions that predate lineage tracking; "
                "its revision bundles cannot be reconstructed"
            )
        revision = target_registry.materialize_revision(
            legacy_base, sequence=0, parent=None, effective_epoch=0,
        )
        lineage = base_lineage(run_id, legacy_base, revision)
    else:
        target_registry.bundles.mkdir(parents=True, exist_ok=True)
        for entry in lineage.revisions:
            origin = registry._bundle_path(entry.fingerprint)
            destination = target_registry._bundle_path(entry.fingerprint)
            if destination.exists():
                continue
            scratch = Path(mkdtemp(prefix=".lineage-", dir=target_registry.bundles))
            try:
                for filename in (DATASET_RECORDS, DATASET_MANIFEST):
                    write_new(scratch / filename, limited_read(origin / filename, 8 * 1024 * 1024))
                fsync_directory(scratch)
                scratch.rename(destination)
                fsync_directory(target_registry.bundles)
            finally:
                if scratch.exists():
                    shutil.rmtree(scratch)
    payload = encoded(lineage.to_v1())
    write_new(target.root / LINEAGE_NAME, payload)
    fsync_directory(target.root)
    return lineage_digest(lineage), len(lineage.revisions)


def export_checkpoint(
    source: SnapshotStore, destination: Path, *, generation: int | None = None,
    legacy_base: Dataset | None = None,
) -> PortableIndex:
    destination = destination.resolve()
    if destination.exists() or destination.is_relative_to(source.root):
        raise Conflict("checkpoint destination must be a new directory outside the source workspace")
    ref = _visible_ref(source, generation)
    initial = source.open(ref)
    if initial is None:
        raise Corrupt("export head is missing")
    run_id = initial.state.run_id
    floor = source.group_epoch(run_id)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(mkdtemp(prefix=".checkpoint-export-", dir=destination.parent))
    try:
        target = SnapshotStore(staged)
        for snapshot in source.list(ref):
            if snapshot.receipt is not None and snapshot.receipt.group_epoch > floor:
                raise Corrupt("receipt group exceeds the source group counter")
            _copy_object(source, target, snapshot)
        lineage_digest_value, revision_count = _copy_lineage(
            source, target, run_id=run_id, legacy_base=legacy_base,
        )
        index = PortableIndex(
            run_id, initial.state.plan.dataset, ref, floor, ref.generation + 1,
            lineage_digest_value, revision_count,
        )
        write_new(staged / PACKAGE, encoded(index.to_v1()))
        fsync_directory(staged)
        staged.rename(destination)
        fsync_directory(destination.parent)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    return index


def check_export(source: Path, *, required_dataset: str | None = None) -> PortableIndex:
    index = PortableIndex.read(source)
    if required_dataset is not None and required_dataset != index.dataset:
        raise Conflict("export was created with a different data identity")
    store = SnapshotStore(source)
    count = 0
    for row in store.list(index.head):
        count += 1
        if row.state.run_id != index.run_id:
            raise Corrupt("export identity differs from its committed snapshots")
        if row.receipt is not None and row.receipt.group_epoch > index.group_floor:
            raise Corrupt("export counters precede a committed worker group")
    if count != index.object_count:
        raise Corrupt("portable checkpoint does not contain its complete lineage")
    registry = LineageStore(source)
    lineage = registry.read()
    if lineage is None or lineage_digest(lineage) != index.lineage_sha256:
        raise Corrupt("portable lineage register does not match its index")
    if len(lineage.revisions) != index.revision_count:
        raise Corrupt("portable lineage revision count does not match its index")
    for revision in lineage.revisions:
        registry.open_revision(revision)
    return index


def import_checkpoint(
    source: Path, destination: SnapshotStore, *, required_dataset: str | None = None,
) -> PortableIndex:
    source = source.resolve()
    if source == destination.root or source.is_relative_to(destination.root) or destination.root.is_relative_to(source):
        raise Conflict("checkpoint source and destination must be independent directories")
    index = check_export(source, required_dataset=required_dataset)
    archive = SnapshotStore(source)
    with destination.writer():
        existing = destination.head()
        if existing is not None and existing != index.head:
            raise Conflict("target already has an unrelated committed head")
        for snapshot in archive.list(index.head):
            _copy_object(archive, destination, snapshot)
        destination.ensure_group_floor(index.run_id, index.group_floor)
        lineage_payload = limited_read(source / LINEAGE_NAME, 8 * 1024 * 1024)
        target_registry = LineageStore(destination.root)
        source_registry = LineageStore(source)
        lineage = source_registry.read()
        assert lineage is not None
        target_registry.bundles.mkdir(parents=True, exist_ok=True)
        for revision in lineage.revisions:
            origin = source_registry._bundle_path(revision.fingerprint)
            bundle_target = target_registry._bundle_path(revision.fingerprint)
            if not bundle_target.exists():
                scratch = Path(mkdtemp(prefix=".lineage-", dir=target_registry.bundles))
                try:
                    for filename in (DATASET_RECORDS, DATASET_MANIFEST):
                        write_new(scratch / filename, limited_read(origin / filename, 8 * 1024 * 1024))
                    fsync_directory(scratch)
                    scratch.rename(bundle_target)
                    fsync_directory(target_registry.bundles)
                finally:
                    if scratch.exists():
                        shutil.rmtree(scratch)
        atomic_write(destination.root / LINEAGE_NAME, lineage_payload)
        if existing is None:
            atomic_write(destination.head_path, encoded({"version": 1, "snapshot": index.head.to_json()}))
    return index
