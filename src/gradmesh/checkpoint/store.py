"""File-backed single-writer snapshots with a durable visibility boundary."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import errno
from enum import StrEnum
import fcntl
from pathlib import Path
import shutil
from tempfile import mkdtemp

from ..codec import (
    atomic_write, decode, digest, encoded, fields, fsync_directory, integer, limited_read, write_new,
)
from ..errors import Conflict, Corrupt, Invalid
from ..trainer.state import TrainingState
from .format import (
    MAX_STATE_BYTES, META, RECEIPT, STATE, Manifest, Receipt, Snapshot, SnapshotCodecV1, SnapshotRef,
)
from .lineage import (
    LineageEntry, entry_from_snapshot, read_lineage_index, write_lineage_index,
)

HEAD_NAME = "HEAD"
EPOCH_NAME = "group.v1.json"


class CommitPhase(StrEnum):
    STAGED = "snapshot_staged"
    PUBLISHED = "head_published"


CommitHook = Callable[[CommitPhase, Snapshot], None]


def _no_hook(phase: CommitPhase, record: Snapshot) -> None:
    return None


@dataclass(slots=True)
class ReadMetrics:
    metadata_reads: int = 0
    state_reads: int = 0
    receipt_reads: int = 0
    bytes: int = 0

    def record(self, filename: str, amount: int) -> None:
        if filename == META:
            self.metadata_reads += 1
        elif filename == STATE:
            self.state_reads += 1
        elif filename == RECEIPT:
            self.receipt_reads += 1
        self.bytes += amount

    def to_json(self) -> dict[str, int]:
        return {
            "metadata_reads": self.metadata_reads, "state_reads": self.state_reads,
            "receipt_reads": self.receipt_reads, "bytes": self.bytes,
        }


class SnapshotStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.objects = self.root / "snapshots"
        self.head_path = self.root / HEAD_NAME
        self._writing = False
        self.read_metrics = ReadMetrics()

    @contextmanager
    def writer(self) -> Iterator["SnapshotStore"]:
        if self._writing:
            raise Conflict("this snapshot store already holds the writer lock")
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".writer.lock").open("a+b") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EACCES):
                    raise Conflict(f"workspace already has a trainer: {self.root}") from exc
                raise
            self._writing = True
            try:
                yield self
            finally:
                self._writing = False

    def _require_writer(self) -> None:
        if not self._writing:
            raise Conflict("snapshot mutations require the workspace writer lock")

    def head(self) -> SnapshotRef | None:
        try:
            raw = limited_read(self.head_path, 4096)
        except FileNotFoundError:
            return None
        try:
            head = fields(decode(raw), ("version", "snapshot"), "HEAD")
            integer(head["version"], "HEAD version", 1, 1)
            return SnapshotRef.from_json(head["snapshot"])
        except Invalid as exc:
            raise Corrupt(f"cannot decode HEAD: {exc}") from exc

    def manifest(self, ref: SnapshotRef) -> Manifest:
        try:
            raw = self._read_object(ref, META, 65_536)
            return SnapshotCodecV1.verify_metadata(ref, raw, decode(raw))
        except (OSError, Invalid) as exc:
            raise Corrupt(f"cannot open manifest {ref.digest}: {exc}") from exc

    def _read_object(self, ref: SnapshotRef, filename: str, limit: int) -> bytes:
        data = limited_read(self.objects / ref.digest / filename, limit)
        self.read_metrics.record(filename, len(data))
        return data

    def _lineage_entries(self) -> tuple[LineageEntry, ...]:
        """Load the committed index entries, rebuilding the projection if it is absent.

        A corrupt or stale index is ignored in favor of a manifest/Receipt-only
        rebuild, so the freshly written index always matches the current HEAD.
        """
        index = read_lineage_index(self)
        if index is None:
            from .lineage import rebuild_lineage_index

            rebuilt = rebuild_lineage_index(self)
            return () if rebuilt is None else rebuilt.entries
        return index.entries

    def _publish_lineage(self, parent: Snapshot | None, result: Snapshot) -> None:
        # Project the chain strictly below the new snapshot, then append it.
        # Reloading the current index is cheap; a missing or inconsistent index
        # triggers a manifest/Receipt-only rebuild. Anchoring on the parent keeps
        # resumed, recovered, or repeated publications from duplicating a
        # committed generation, including the genesis publication.
        if parent is None:
            prefix: tuple[LineageEntry, ...] = ()
        else:
            entries = self._lineage_entries()
            # The store's HEAD has already advanced to ``result`` by the time this
            # runs, so a previously written index may already contain result's
            # generation. Keep only entries older than the new generation.
            prefix = tuple(entry for entry in entries if entry.generation < result.ref.generation)
            parent_generation = parent.ref.generation
            present = {entry.generation for entry in prefix}
            if parent_generation not in present:
                from .lineage import rebuild_lineage_index

                rebuilt = rebuild_lineage_index(self)
                rebuilt_entries = () if rebuilt is None else rebuilt.entries
                prefix = tuple(
                    entry for entry in rebuilt_entries if entry.generation < result.ref.generation
                )
                if parent.ref.generation not in {entry.generation for entry in prefix}:
                    raise Corrupt("lineage index cannot locate the committed parent")
            expected = set(range(result.ref.generation))
            if {entry.generation for entry in prefix} != expected:
                raise Corrupt("lineage index is missing committed predecessors")
        parent_digest = None if parent is None else parent.ref.digest
        extended = (*prefix, entry_from_snapshot(parent_digest, result))
        write_lineage_index(self, result.ref, extended)

    def open(self, ref: SnapshotRef | None = None) -> Snapshot | None:
        selected = self.head() if ref is None else ref
        if selected is None:
            return None
        metadata = self.manifest(selected)
        try:
            raw_state = self._read_object(selected, STATE, MAX_STATE_BYTES)
            if digest(raw_state) != metadata.state_digest:
                raise Corrupt("optimizer state digest mismatch")
            state = TrainingState.from_v1(decode(raw_state))
            receipt = None
            if metadata.receipt_digest is not None:
                raw_receipt = self._read_object(selected, RECEIPT, MAX_STATE_BYTES)
                if digest(raw_receipt) != metadata.receipt_digest:
                    raise Corrupt("step receipt digest mismatch")
                receipt = Receipt.from_v1(decode(raw_receipt))
            snapshot = Snapshot(selected, metadata, state, receipt)
            snapshot.validate()
            return snapshot
        except (OSError, Invalid) as exc:
            raise Corrupt(f"cannot open snapshot {selected.digest}: {exc}") from exc

    def list(self, start: SnapshotRef | None = None) -> Iterator[Snapshot]:
        """Yield a single committed lineage from newest to oldest."""
        ref = self.head() if start is None else start
        child: Snapshot | None = None
        while ref is not None:
            current = self.open(ref)
            if current is None:
                raise Corrupt("committed reference has no snapshot")
            if child is not None:
                child.validate_parent(current)
            yield current
            child = current
            ref = current.manifest.parent

    def publish(
        self,
        state: TrainingState,
        *,
        parent: Snapshot | None,
        receipt: Receipt | None,
        hook: CommitHook = _no_hook,
    ) -> Snapshot:
        self._require_writer()
        expected = None if parent is None else parent.ref
        if self.head() != expected:
            raise Conflict("HEAD changed before snapshot publication")
        result, files = SnapshotCodecV1.encode(state, expected, receipt)
        if parent is not None:
            result.validate_parent(parent)
        self.objects.mkdir(exist_ok=True)
        fsync_directory(self.root)
        staged = Path(mkdtemp(prefix=".staged-", dir=self.objects))
        try:
            for filename, payload in files.items():
                write_new(staged / filename, payload)
            fsync_directory(staged)
            hook(CommitPhase.STAGED, result)
            destination = self.objects / result.ref.digest
            if destination.exists():
                prior = self.open(result.ref)
                if prior != result:
                    raise Corrupt("snapshot path already exists with different contents")
            else:
                staged.rename(destination)
                fsync_directory(self.objects)
            atomic_write(self.head_path, encoded({"version": 1, "snapshot": result.ref.to_json()}))
            # The index is a pure projection of the now-visible HEAD: it never
            # names a snapshot before publication, and a failure here leaves the
            # authoritative chain intact (readers transparently walk the chain).
            try:
                self._publish_lineage(parent, result)
            except (OSError, Invalid, Corrupt):
                pass
            hook(CommitPhase.PUBLISHED, result)
            return result
        finally:
            if staged.exists():
                shutil.rmtree(staged)

    def reserve_group_epoch(self, run_id: str) -> int:
        self._require_writer()
        generation = integer(self.group_epoch(run_id) + 1, "next group epoch", 1)
        self.ensure_group_floor(run_id, generation)
        return generation

    def group_epoch(self, run_id: str) -> int:
        try:
            value = decode(limited_read(self.root / EPOCH_NAME, 4096))
        except FileNotFoundError:
            return 0
        try:
            document = fields(value, ("version", "run_id", "group_epoch"), "group epoch state")
            integer(document["version"], "group counter version", 1, 1)
            if document["run_id"] != run_id:
                raise Corrupt("persisted group counter belongs to a different run")
            return integer(document["group_epoch"], "group epoch", 1)
        except Invalid as exc:
            raise Corrupt(f"invalid group counter: {exc}") from exc

    def ensure_group_floor(self, run_id: str, floor: int) -> None:
        self._require_writer()
        integer(floor, "persisted group floor")
        if floor > self.group_epoch(run_id):
            path = self.root / EPOCH_NAME
            atomic_write(path, encoded({"version": 1, "run_id": run_id, "group_epoch": floor}))
