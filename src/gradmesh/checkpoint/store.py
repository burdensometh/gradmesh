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
from ..formats import STATE_FORMAT_BINARY, STATE_FORMAT_V1, normalize_state_format
from ..trainer.state import TrainingState
from .binary import decode_state, encode_state, source_digest
from .format import (
    BINARY_STATE, MAX_STATE_BYTES, META, RECEIPT, STATE, STATE_FILES, Manifest, Receipt, Snapshot,
    SnapshotCodecV1, SnapshotRef,
)

HEAD_NAME = "HEAD"
EPOCH_NAME = "group.v1.json"


class CommitPhase(StrEnum):
    STAGED = "snapshot_staged"
    PUBLISHED = "head_published"


class ConversionPhase(StrEnum):
    PREPARED = "conversion_prepared"
    STAGED = "conversion_staged"
    VERIFIED = "conversion_verified"

CommitHook = Callable[[CommitPhase, Snapshot], None]
ConversionHook = Callable[[ConversionPhase, Snapshot], None]


def _no_hook(phase: CommitPhase, record: Snapshot) -> None:
    return None


def _no_conversion_hook(phase: ConversionPhase, record: Snapshot) -> None:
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
        elif filename in (STATE, BINARY_STATE):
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

    def _read_state_file(
        self, ref: SnapshotRef, metadata: Manifest, filename: str,
    ) -> TrainingState:
        raw = self._read_object(ref, filename, MAX_STATE_BYTES)
        if filename == BINARY_STATE:
            # source_digest verifies the signature and returns the canonical v1
            # digest; decode_state proves the payload reproduces that document.
            if source_digest(raw) != metadata.state_digest:
                raise Corrupt("binary state declares a different canonical digest")
            return decode_state(raw)
        if digest(raw) != metadata.state_digest:
            raise Corrupt("optimizer state digest mismatch")
        state = TrainingState.from_v1(decode(raw))
        if digest(encoded(state.to_v1())) != metadata.state_digest:
            raise Corrupt("state does not match its manifest digest")
        return state

    def _read_state(self, ref: SnapshotRef, metadata: Manifest) -> tuple[TrainingState, str, tuple[str, ...]]:
        """Load the state file, preferring a binary payload and falling back to v1.

        The binary representation is optional. A missing or unusable binary
        file never hides an intact canonical v1 document. If neither exists,
        the snapshot cannot be opened.
        """
        directory = self.objects / ref.digest
        available = tuple(name for name in STATE_FILES if (directory / name).is_file())
        binary_problem: str | None = None
        if BINARY_STATE in available:
            try:
                return self._read_state_file(ref, metadata, BINARY_STATE), STATE_FORMAT_BINARY, available
            except (OSError, Invalid) as exc:
                binary_problem = f"binary state unusable: {exc}"
        if STATE in available:
            return self._read_state_file(ref, metadata, STATE), STATE_FORMAT_V1, available
        if binary_problem is not None:
            raise Corrupt(binary_problem)
        raise Corrupt("snapshot has no supported state file")

    def open(self, ref: SnapshotRef | None = None) -> Snapshot | None:
        selected = self.head() if ref is None else ref
        if selected is None:
            return None
        metadata = self.manifest(selected)
        try:
            state, state_format, available = self._read_state(selected, metadata)
            receipt = None
            if metadata.receipt_digest is not None:
                raw_receipt = self._read_object(selected, RECEIPT, MAX_STATE_BYTES)
                if digest(raw_receipt) != metadata.receipt_digest:
                    raise Corrupt("step receipt digest mismatch")
                receipt = Receipt.from_v1(decode(raw_receipt))
            snapshot = Snapshot(selected, metadata, state, receipt, state_format, available)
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
        state_format: str = STATE_FORMAT_V1,
    ) -> Snapshot:
        self._require_writer()
        expected = None if parent is None else parent.ref
        if self.head() != expected:
            raise Conflict("HEAD changed before snapshot publication")
        result, files = SnapshotCodecV1.encode(state, expected, receipt, state_format=state_format)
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
                if prior is None or not prior.same_commit(result):
                    raise Corrupt("snapshot path already exists with different contents")
            else:
                staged.rename(destination)
                fsync_directory(self.objects)
            atomic_write(self.head_path, encoded({"version": 1, "snapshot": result.ref.to_json()}))
            hook(CommitPhase.PUBLISHED, result)
            return result
        finally:
            if staged.exists():
                shutil.rmtree(staged)

    def rewrite_state_format(
        self, ref: SnapshotRef, state_format: str, *, hook: ConversionHook = _no_conversion_hook,
    ) -> Snapshot:
        """Change one committed object's state representation in place.

        The object keeps its identifier and every digest recorded in its
        manifest because the canonical v1 state is unchanged. The new file is
        written atomically beside the old one and verified before the old file
        is removed. An interruption therefore leaves either the previous
        representation alone or both representations present, never a snapshot
        whose only state is partially written, so the last usable HEAD survives.
        """
        self._require_writer()
        state_format = normalize_state_format(state_format)
        current = self.open(ref)
        if current is None:
            raise Corrupt("cannot convert a missing snapshot")
        destination = self.objects / ref.digest
        canonical = encoded(current.state.to_v1())
        if digest(canonical) != current.manifest.state_digest:
            raise Corrupt("committed state does not match the manifest digest")
        if state_format == STATE_FORMAT_BINARY:
            payload, filename, stale = encode_state(current.state), BINARY_STATE, STATE
        else:
            payload, filename, stale = canonical, STATE, BINARY_STATE
        if len(payload) > MAX_STATE_BYTES:
            raise Invalid("converted state exceeds the checkpoint limit")
        # PREPARED models an interruption before the new payload exists.
        hook(ConversionPhase.PREPARED, current)
        # Write the new representation atomically and durably first. The old
        # file stays in place until verification succeeds, so an interruption at
        # any boundary leaves a readable HEAD: the previous representation is
        # intact until the new one is complete.
        atomic_write(destination / filename, payload)
        fsync_directory(destination)
        hook(ConversionPhase.STAGED, current)
        try:
            # Verify the file just written, not whichever representation `open`
            # would now prefer, so a json-v1 rewrite is checked even while an
            # older binary file is still present.
            converted_state = self._read_state_file(ref, current.manifest, filename)
        except (OSError, Invalid) as exc:
            # A rejected new file must not shadow a still-valid old one.
            (destination / filename).unlink(missing_ok=True)
            fsync_directory(destination)
            raise Corrupt(f"converted snapshot failed verification: {exc}") from exc
        if converted_state != current.state:
            (destination / filename).unlink(missing_ok=True)
            fsync_directory(destination)
            raise Corrupt("converted snapshot does not match its committed state")
        hook(ConversionPhase.VERIFIED, current)
        stale_path = destination / stale
        if stale_path.exists():
            stale_path.unlink()
            fsync_directory(destination)
        return self.open(ref)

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
