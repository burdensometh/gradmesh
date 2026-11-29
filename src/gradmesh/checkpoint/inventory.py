"""Offline inventory for visible snapshots, pending staging, and recovery consistency."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..codec import expect_digest
from ..errors import Corrupt, Invalid
from ..formats import STATE_FORMAT_BINARY, STATE_FORMAT_V1
from .format import BINARY_STATE, META, RECEIPT, STATE_FILES, SnapshotRef
from .store import SnapshotStore

MAX_EXAMPLES = 40


@dataclass(frozen=True, slots=True)
class InventoryIssue:
    category: str
    message: str
    object_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {"category": self.category, "message": self.message, "object": self.object_id}


@dataclass(slots=True)
class Inventory:
    visible: int = 0
    applied: int = 0
    skipped: int = 0
    object_count: int = 0
    unreachable: int = 0
    incomplete: int = 0
    total_bytes: int = 0
    group_floor: int | None = None
    latest_group: int = 0
    head: SnapshotRef | None = None
    errors: int = 0
    v1_snapshots: int = 0
    binary_snapshots: int = 0
    issues: list[InventoryIssue] = field(default_factory=list)
    orphans: list[str] = field(default_factory=list)
    staged: list[str] = field(default_factory=list)

    @property
    def consistent(self) -> bool:
        return self.errors == 0

    def issue(self, category: str, message: str, identity: str | None = None) -> None:
        self.errors += 1
        if len(self.issues) < MAX_EXAMPLES:
            self.issues.append(InventoryIssue(category, message, identity))

    def to_json(self) -> dict[str, Any]:
        return {
            "consistent": self.consistent, "head": None if self.head is None else self.head.to_json(),
            "visible_snapshots": self.visible, "applied": self.applied, "skipped": self.skipped,
            "state_formats": {
                STATE_FORMAT_V1: self.v1_snapshots, STATE_FORMAT_BINARY: self.binary_snapshots,
            },
            "expected_group_floor": self.latest_group, "group_floor": self.group_floor,
            "object_count": self.object_count, "unreachable_objects": self.unreachable,
            "staging_directories": self.incomplete, "logical_bytes": self.total_bytes,
            "errors": self.errors, "issues": [item.to_json() for item in self.issues],
            "orphan_examples": self.orphans, "staging_examples": self.staged,
        }


def _directory_size(path: Path, inventory: Inventory) -> None:
    for filename in (META, RECEIPT, *STATE_FILES):
        entry = path / filename
        try:
            if entry.is_file():
                inventory.total_bytes += entry.stat().st_size
        except OSError as exc:
            inventory.issue("io_error", str(exc), path.name)


def _catalog(store: SnapshotStore, inventory: Inventory, visible: set[str]) -> None:
    if not store.objects.exists():
        return
    for path in store.objects.iterdir():
        if path.name.startswith((".staged-", ".transfer-")) and path.is_dir():
            inventory.incomplete += 1
            if len(inventory.staged) < MAX_EXAMPLES:
                inventory.staged.append(path.name)
            continue
        if path.is_symlink() or not path.is_dir():
            inventory.issue("unexpected_entry", "snapshot storage contains a non-directory entry", path.name)
            continue
        try:
            expect_digest(path.name, "object directory")
        except Invalid as exc:
            inventory.issue("unexpected_entry", str(exc), path.name)
            continue
        inventory.object_count += 1
        _directory_size(path, inventory)
        if path.name not in visible:
            inventory.unreachable += 1
            if len(inventory.orphans) < MAX_EXAMPLES:
                inventory.orphans.append(path.name)


def take_inventory(store: SnapshotStore) -> Inventory:
    """Inspect an offline workspace without mutating or promoting any objects."""
    inventory = Inventory()
    visible: set[str] = set()
    run_id = None
    group_latest = None
    try:
        inventory.head = store.head()
        if inventory.head is not None:
            for snapshot in store.list(inventory.head):
                visible.add(snapshot.ref.digest)
                inventory.visible += 1
                if BINARY_STATE in snapshot.state_available:
                    inventory.binary_snapshots += 1
                else:
                    inventory.v1_snapshots += 1
                run_id = snapshot.state.run_id
                receipt = snapshot.receipt
                if receipt is None:
                    continue
                inventory.applied += bool(receipt.weight)
                inventory.skipped += not receipt.weight
                if group_latest is not None and group_latest < receipt.group_epoch:
                    inventory.issue("group_order", "group epoch decreases toward the committed head", snapshot.ref.digest)
                group_latest = receipt.group_epoch
                inventory.latest_group = max(inventory.latest_group, group_latest)
    except (Corrupt, Invalid, OSError) as exc:
        inventory.issue("visible_chain", str(exc), None if inventory.head is None else inventory.head.digest)
    if run_id is not None:
        try:
            inventory.group_floor = store.group_epoch(run_id)
            if inventory.group_floor < inventory.latest_group:
                inventory.issue("group_counter", "persistent group counter is below a committed receipt")
        except (Corrupt, Invalid, OSError) as exc:
            inventory.issue("group_counter", str(exc))
    try:
        _catalog(store, inventory, visible)
    except OSError as exc:
        inventory.issue("object_catalog", str(exc))
    inventory.orphans.sort()
    inventory.staged.sort()
    return inventory
