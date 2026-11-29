"""The committed v1 checkpoint, including optimizer state and step receipt."""

from dataclasses import dataclass
from typing import Any

from ..codec import digest, encoded, expect_digest, fields, integer, name, number, object_digest
from ..data import Cursor
from ..errors import Corrupt, Invalid
from ..trainer.state import TrainingState

STATE = "state.v1.json"
META = "snapshot.v1.json"
RECEIPT = "receipt.v1.json"
MAX_STATE_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Receipt:
    attempt: str
    group_epoch: int
    workers: int
    start: Cursor
    end: Cursor
    committed_step: int
    count: int
    active: int
    microbatches: int
    coverage_sha256: str
    weight: float
    learning_rate: float
    loss: float | None
    gradient: tuple[float, ...]

    def __post_init__(self) -> None:
        name(self.attempt, "receipt attempt")
        integer(self.group_epoch, "receipt group", 1)
        integer(self.workers, "receipt workers", 2, 64)
        integer(self.committed_step, "receipt step")
        integer(self.count, "window record count", 1, 8192)
        integer(self.active, "active sample count", 0, self.count)
        integer(self.microbatches, "receipt microbatches", 1, self.count)
        expect_digest(self.coverage_sha256, "window coverage")
        if self.end <= self.start or number(self.weight, "receipt weight") < 0:
            raise Invalid("invalid receipt window or weight")
        if number(self.learning_rate, "receipt learning rate") < 0:
            raise Invalid("negative receipt learning rate")
        if not self.weight:
            if self.loss is not None or self.active or any(self.gradient):
                raise Invalid("skipped receipts may not contain positive-weight metrics")
        else:
            if not self.active or self.loss is None or number(self.loss, "receipt loss") < 0:
                raise Invalid("applied receipts require a valid active count and a finite loss")
        if not self.gradient:
            raise Invalid("receipt gradient has no values")
        for component in self.gradient:
            number(component, "receipt gradient")

    @property
    def kind(self) -> str:
        return "applied" if self.weight else "zero-weight-skip"

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "kind": self.kind, "attempt": self.attempt, "group_epoch": self.group_epoch,
            "workers": self.workers, "cursor_start": self.start.to_json(), "cursor_end": self.end.to_json(),
            "committed_step": self.committed_step, "sample_count": self.count, "active_samples": self.active,
            "microbatches": self.microbatches, "coverage_sha256": self.coverage_sha256, "weight": self.weight,
            "learning_rate": self.learning_rate, "loss_before_update": self.loss, "gradient": list(self.gradient),
        }

    @classmethod
    def from_v1(cls, value: Any) -> "Receipt":
        raw = fields(
            value, ("version", "kind", "attempt", "group_epoch", "workers", "cursor_start", "cursor_end",
                    "committed_step", "sample_count", "active_samples", "microbatches", "coverage_sha256",
                    "weight", "learning_rate", "loss_before_update", "gradient"), "step receipt",
        )
        integer(raw["version"], "receipt version", 1, 1)
        gradient = raw["gradient"]
        if not isinstance(gradient, list) or len(gradient) > 65_536:
            raise Invalid("receipt gradient exceeds layout limits")
        receipt = cls(
            raw["attempt"], raw["group_epoch"], raw["workers"], Cursor.from_json(raw["cursor_start"]),
            Cursor.from_json(raw["cursor_end"]), raw["committed_step"], raw["sample_count"], raw["active_samples"],
            raw["microbatches"], raw["coverage_sha256"], number(raw["weight"], "gradient weight"),
            number(raw["learning_rate"], "receipt learning rate"), raw["loss_before_update"],
            tuple(number(value, "gradient") for value in gradient),
        )
        if raw["kind"] != receipt.kind:
            raise Invalid("receipt kind does not match its weight")
        return receipt


@dataclass(frozen=True, slots=True)
class SnapshotRef:
    generation: int
    digest: str

    def __post_init__(self) -> None:
        integer(self.generation, "commit generation")
        expect_digest(self.digest, "snapshot digest")

    def to_json(self) -> dict[str, Any]:
        return {"generation": self.generation, "sha256": self.digest}

    @classmethod
    def from_json(cls, value: Any) -> "SnapshotRef":
        raw = fields(value, ("generation", "sha256"), "snapshot reference")
        return cls(raw["generation"], raw["sha256"])


@dataclass(frozen=True, slots=True)
class Manifest:
    generation: int
    parent: SnapshotRef | None
    state_digest: str
    receipt_digest: str | None

    def __post_init__(self) -> None:
        integer(self.generation, "commit generation")
        expect_digest(self.state_digest, "state file digest")
        if self.generation == 0:
            if self.parent is not None or self.receipt_digest is not None:
                raise Invalid("initial snapshot may not have a parent or step receipt")
            return
        if self.parent is None or self.parent.generation + 1 != self.generation:
            raise Invalid("snapshot parent generation is not its predecessor")
        expect_digest(self.receipt_digest, "receipt file digest")

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "generation": self.generation,
            "parent": None if self.parent is None else self.parent.to_json(),
            "state_sha256": self.state_digest, "receipt_sha256": self.receipt_digest,
        }

    @classmethod
    def from_v1(cls, value: Any) -> "Manifest":
        raw = fields(value, ("version", "generation", "parent", "state_sha256", "receipt_sha256"), "snapshot manifest")
        integer(raw["version"], "snapshot version", 1, 1)
        parent = None if raw["parent"] is None else SnapshotRef.from_json(raw["parent"])
        return cls(raw["generation"], parent, raw["state_sha256"], raw["receipt_sha256"])


@dataclass(frozen=True, slots=True)
class Snapshot:
    ref: SnapshotRef
    manifest: Manifest
    state: TrainingState
    receipt: Receipt | None

    def validate(self) -> None:
        if self.ref.generation != self.manifest.generation:
            raise Corrupt("snapshot generation disagrees with HEAD or parent reference")
        receipt = self.receipt
        if receipt is None:
            if self.ref.generation or self.state != TrainingState.initial(self.state.run_id, self.state.plan):
                raise Corrupt("invalid genesis state")
            return
        if not self.ref.generation:
            raise Corrupt("genesis may not have a receipt")
        if (
            receipt.end != self.state.cursor or receipt.committed_step != self.state.step
            or receipt.learning_rate != self.state.plan.optimizer.rate
            or len(receipt.gradient) != len(self.state.parameters)
        ):
            raise Corrupt("receipt does not agree with its optimizer state")

    def validate_parent(self, parent: "Snapshot") -> None:
        receipt = self.receipt
        if self.manifest.parent != parent.ref or receipt is None:
            raise Corrupt("snapshot points to a different parent")
        if (
            parent.state.run_id != self.state.run_id or parent.state.plan != self.state.plan
            or parent.state.cursor != receipt.start
            or parent.state.step + bool(receipt.weight) != self.state.step
            or parent.state.weight_seen + receipt.weight != self.state.weight_seen
        ):
            raise Corrupt("snapshot and parent do not form one training step")
        if (parent.state.ema is None) != (self.state.ema is None):
            raise Corrupt("EMA availability must stay fixed along a committed lineage")
        if not receipt.weight and (
            self.state.parameters != parent.state.parameters
            or self.state.velocity != parent.state.velocity
            or self.state.ema != parent.state.ema
        ):
            raise Corrupt("skipped snapshot changed optimizer state")
        if receipt.weight and self.state.ema is not None:
            expected = self.state.plan.ema.advance(parent.state.ema, self.state.parameters)
            if expected != self.state.ema:
                raise Corrupt("EMA view does not follow its configured decay trajectory")


class SnapshotCodecV1:
    @staticmethod
    def encode(
        state: TrainingState, parent: SnapshotRef | None, receipt: Receipt | None,
    ) -> tuple[Snapshot, dict[str, bytes]]:
        state_bytes = encoded(state.to_v1())
        receipt_bytes = None if receipt is None else encoded(receipt.to_v1())
        if len(state_bytes) > MAX_STATE_BYTES or (receipt_bytes and len(receipt_bytes) > MAX_STATE_BYTES):
            raise Invalid("checkpoint is larger than the v1 limit")
        generation = 0 if parent is None else parent.generation + 1
        manifest = Manifest(
            generation, parent, digest(state_bytes), None if receipt_bytes is None else digest(receipt_bytes),
        )
        metadata = encoded(manifest.to_v1())
        ref = SnapshotRef(generation, digest(metadata))
        snapshot = Snapshot(ref, manifest, state, receipt)
        snapshot.validate()
        data = {META: metadata, STATE: state_bytes}
        if receipt_bytes is not None:
            data[RECEIPT] = receipt_bytes
        return snapshot, data

    @staticmethod
    def verify_metadata(ref: SnapshotRef, raw: bytes, decoded: Any) -> Manifest:
        if digest(raw) != ref.digest:
            raise Corrupt("snapshot metadata digest mismatch")
        metadata = Manifest.from_v1(decoded)
        if metadata.generation != ref.generation:
            raise Corrupt("snapshot metadata generation mismatch")
        return metadata
