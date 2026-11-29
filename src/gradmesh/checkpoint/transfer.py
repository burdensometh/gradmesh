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
from ..data.order import OrderPlan, read_order_plan, write_order_plan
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
    order: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        name(self.run_id, "export run ID")
        expect_digest(self.dataset, "export dataset identity")
        integer(self.group_floor, "export group floor")
        integer(self.object_count, "export object count", 1)
        if self.object_count != self.head.generation + 1:
            raise Invalid("checkpoint object count disagrees with head generation")
        if self.order is not None:
            plan = OrderPlan.from_v1(self.order)
            if plan.run_id != self.run_id or plan.dataset != self.dataset:
                raise Invalid("exported order plan belongs to a different run or dataset")

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "run_id": self.run_id, "dataset": self.dataset, "head": self.head.to_json(),
            "group_floor": self.group_floor, "object_count": self.object_count, "order": self.order,
        }

    @classmethod
    def read(cls, root: Path) -> "PortableIndex":
        try:
            raw = fields(
                decode(limited_read(root / PACKAGE, 65_536)),
                ("version", "run_id", "dataset", "head", "group_floor", "object_count"),
                "portable checkpoint index", ("order",),
            )
            integer(raw["version"], "portable version", 1, 1)
            order = raw.get("order")
            if order is not None and not isinstance(order, dict):
                raise Invalid("portable order plan must be an object")
            return cls(
                raw["run_id"], raw["dataset"], SnapshotRef.from_json(raw["head"]),
                raw["group_floor"], raw["object_count"], order,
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
    order = read_order_plan(source.root)
    order_v1 = None if order is None else order.to_v1()
    index = PortableIndex(run_id, initial.state.plan.dataset, ref, floor, ref.generation + 1, order_v1)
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
    if index.order is not None:
        plan = OrderPlan.from_v1(index.order)
        if plan.run_id != index.run_id or plan.dataset != index.dataset:
            raise Corrupt("exported order plan disagrees with the portable index")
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
        if index.order is not None:
            existing_order = read_order_plan(destination.root)
            plan = OrderPlan.from_v1(index.order)
            if existing_order is None:
                write_order_plan(destination.root, plan)
            elif existing_order != plan:
                raise Conflict("target already has a different order plan")
        if existing is None:
            atomic_write(destination.head_path, encoded({"version": 1, "snapshot": index.head.to_json()}))
    return index
