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
from ..errors import Conflict, Corrupt, Invalid
from .format import (
    MAX_STATE_BYTES, META, RECEIPT, STATE, STATE_FILES, Snapshot, SnapshotRef,
)
from .store import SnapshotStore

PACKAGE = "checkpoint-export.v1.json"


@dataclass(frozen=True, slots=True)
class PortableIndex:
    run_id: str
    dataset: str
    head: SnapshotRef
    group_floor: int
    object_count: int

    def __post_init__(self) -> None:
        name(self.run_id, "export run ID")
        expect_digest(self.dataset, "export dataset identity")
        integer(self.group_floor, "export group floor")
        integer(self.object_count, "export object count", 1)
        if self.object_count != self.head.generation + 1:
            raise Invalid("checkpoint object count disagrees with head generation")

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "run_id": self.run_id, "dataset": self.dataset, "head": self.head.to_json(),
            "group_floor": self.group_floor, "object_count": self.object_count,
        }

    @classmethod
    def read(cls, root: Path) -> "PortableIndex":
        try:
            raw = fields(
                decode(limited_read(root / PACKAGE, 65_536)),
                ("version", "run_id", "dataset", "head", "group_floor", "object_count"),
                "portable checkpoint index",
            )
            integer(raw["version"], "portable version", 1, 1)
            return cls(
                raw["run_id"], raw["dataset"], SnapshotRef.from_json(raw["head"]),
                raw["group_floor"], raw["object_count"],
            )
        except (OSError, Invalid) as exc:
            raise Corrupt(f"cannot read portable checkpoint index: {exc}") from exc


def _copy_object(source: SnapshotStore, target: SnapshotStore, snapshot: Snapshot) -> None:
    if (target.objects / snapshot.ref.digest).exists():
        known = target.open(snapshot.ref)
        if known is None or not known.same_commit(snapshot):
            raise Corrupt(f"different object already exists at {snapshot.ref.digest}")
        return
    target.objects.mkdir(parents=True, exist_ok=True)
    scratch = Path(mkdtemp(prefix=".transfer-", dir=target.objects))
    origin = source.objects / snapshot.ref.digest
    try:
        # Copy every state representation the source actually stores, in
        # canonical order. A reader accepts either form, so an archive may mix
        # both and need not carry a v1 duplicate of a binary object.
        files = [META, *[name for name in STATE_FILES if (origin / name).is_file()]]
        if snapshot.manifest.receipt_digest is not None:
            files.append(RECEIPT)
        for filename in files:
            raw = limited_read(origin / filename, 65_536 if filename == META else MAX_STATE_BYTES)
            if filename == META and digest(raw) != snapshot.ref.digest:
                raise Corrupt("source changed while copying snapshot metadata")
            if filename == STATE and digest(raw) != snapshot.manifest.state_digest:
                raise Corrupt("source changed while copying optimizer state")
            # A binary state is bound by its own signature and checked on open.
            write_new(scratch / filename, raw)
        fsync_directory(scratch)
        scratch.rename(target.objects / snapshot.ref.digest)
        fsync_directory(target.objects)
        copied = target.open(snapshot.ref)
        if copied is None or not copied.same_commit(snapshot):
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


def export_checkpoint(
    source: SnapshotStore, destination: Path, *, generation: int | None = None,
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
    index = PortableIndex(run_id, initial.state.plan.dataset, ref, floor, ref.generation + 1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(mkdtemp(prefix=".checkpoint-export-", dir=destination.parent))
    try:
        target = SnapshotStore(staged)
        for snapshot in source.list(ref):
            if snapshot.receipt is not None and snapshot.receipt.group_epoch > floor:
                raise Corrupt("receipt group exceeds the source group counter")
            _copy_object(source, target, snapshot)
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
        if row.state.run_id != index.run_id or row.state.plan.dataset != index.dataset:
            raise Corrupt("export identity differs from its committed snapshots")
        if row.receipt is not None and row.receipt.group_epoch > index.group_floor:
            raise Corrupt("export counters precede a committed worker group")
    if count != index.object_count:
        raise Corrupt("portable checkpoint does not contain its complete lineage")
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
        if existing is None:
            atomic_write(destination.head_path, encoded({"version": 1, "snapshot": index.head.to_json()}))
    return index
