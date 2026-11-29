"""Join observed attempts with the authoritative checkpoint chain."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..checkpoint import SnapshotStore
from ..codec import expect_digest, fields, integer, name
from ..errors import Corrupt, Invalid
from .journal import Event, EventJournal


@dataclass(slots=True)
class AttemptEvidence:
    attempt_id: str
    group: int | None = None
    parent: int | None = None
    target_step: int | None = None
    coverage: str | None = None
    started: int | None = None
    aborted: int | None = None
    failure: str | None = None
    rank: int | None = None
    head_generation: int | None = None
    published_event: int | None = None
    recovered_event: int | None = None
    committed_generation: int | None = None
    receipt_kind: str | None = None
    reasons: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> str:
        if self.committed_generation is not None:
            return "committed"
        if self.aborted is not None:
            return "aborted"
        if self.published_event is not None:
            return "unlinked_publication"
        return "unresolved"

    def to_json(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt_id, "group": self.group, "parent_generation": self.parent,
            "target_step": self.target_step, "coverage": self.coverage,
            "start_event": self.started, "abort_event": self.aborted,
            "failure": self.failure, "failure_rank": self.rank, "observed_head": self.head_generation,
            "published_event": self.published_event, "recovery_event": self.recovered_event,
            "committed_generation": self.committed_generation, "receipt_kind": self.receipt_kind,
            "outcome": self.outcome,
            "missing_publication_event": self.committed_generation is not None and self.published_event is None,
            "discrepancies": self.reasons,
        }


class AttemptLedger:
    def __init__(self, store: SnapshotStore):
        self.store = store
        self.entries: dict[str, AttemptEvidence] = {}
        self.read_events = 0
        self.head_generation = 0

    def _entry(self, identity: str) -> AttemptEvidence:
        if identity not in self.entries:
            self.entries[identity] = AttemptEvidence(identity)
        return self.entries[identity]

    @staticmethod
    def _bind(entry: AttemptEvidence, field_name: str, value: int | str, label: str) -> None:
        previous = getattr(entry, field_name)
        if previous is None:
            setattr(entry, field_name, value)
        elif previous != value:
            entry.reasons.append(f"{label} disagrees between authority and evidence")

    def _start(self, event: Event, entry: AttemptEvidence) -> None:
        raw = fields(
            event.detail,
            ("attempt", "group", "generation", "target_step", "cursor", "coverage", "attempt_number"),
            "attempt start", ("resumed_microbatches",),
        )
        if entry.started is not None:
            entry.reasons.append("duplicate attempt start")
            return
        entry.started = event.sequence
        self._bind(entry, "group", integer(raw["group"], "group generation", 1), "group")
        self._bind(entry, "parent", integer(raw["generation"], "parent generation"), "parent")
        self._bind(entry, "target_step", integer(raw["target_step"], "target step", 1), "target step")
        self._bind(entry, "coverage", expect_digest(raw["coverage"], "coverage"), "coverage")

    def _abort(self, event: Event, entry: AttemptEvidence) -> None:
        raw = fields(
            event.detail,
            ("attempt", "group", "generation", "observed_head", "entered_collective", "reason",
             "message", "rank"), "attempt abort",
        )
        if entry.aborted is not None:
            entry.reasons.append("duplicate attempt abort")
            return
        entry.aborted = event.sequence
        entry.failure = name(raw["reason"], "abort reason")
        entry.rank = None if raw["rank"] is None else integer(raw["rank"], "abort rank", 0, 63)
        entry.head_generation = integer(raw["observed_head"], "observed head")
        if raw["group"] is not None:
            self._bind(entry, "group", integer(raw["group"], "aborted group", 1), "group")
        self._bind(entry, "parent", integer(raw["generation"], "abort generation"), "parent")
        if type(raw["entered_collective"]) is not bool or not isinstance(raw["message"], str):
            raise Invalid("invalid attempt abort details")

    def _published(self, event: Event, entry: AttemptEvidence) -> None:
        target = integer(event.detail.get("generation"), "published generation", 1)
        self._bind(entry, "parent", target - 1, "published parent")
        self._bind(entry, "coverage", expect_digest(event.detail.get("coverage"), "published coverage"), "coverage")
        if entry.published_event is not None:
            entry.reasons.append("duplicate HEAD publication event")
        else:
            entry.published_event = event.sequence

    def _event(self, event: Event) -> None:
        if event.kind not in ("attempt_started", "attempt_aborted", "head_published", "commit_recovered"):
            return
        entry = self._entry(name(event.detail.get("attempt"), "event attempt"))
        if event.kind == "attempt_started":
            self._start(event, entry)
        elif event.kind == "attempt_aborted":
            self._abort(event, entry)
        elif event.kind == "head_published":
            self._published(event, entry)
        else:
            generation = integer(event.detail.get("generation"), "recovered generation", 1)
            self._bind(entry, "parent", generation - 1, "recovered parent")
            if entry.recovered_event is not None:
                entry.reasons.append("duplicate commit recovery event")
            else:
                entry.recovered_event = event.sequence

    def scan(self) -> "AttemptLedger":
        self.entries.clear()
        self.read_events = 0
        head = self.store.head()
        if head is None:
            raise Invalid("attempt audit requires a committed workspace")
        self.head_generation = head.generation
        run_id = None
        for row in self.store.list(head):
            receipt = row.receipt
            run_id = row.state.run_id
            if receipt is None:
                continue
            entry = self._entry(receipt.attempt)
            if entry.committed_generation is not None:
                entry.reasons.append("one attempt appears in multiple committed snapshots")
                continue
            entry.committed_generation = row.ref.generation
            entry.receipt_kind = receipt.kind
            entry.group = receipt.group_epoch
            entry.parent = row.ref.generation - 1
            entry.coverage = receipt.coverage_sha256
            entry.target_step = row.state.step if receipt.weight else row.state.step + 1
        try:
            for event in EventJournal.read(self.store.root):
                if event.run_id != run_id:
                    raise Corrupt("attempt log belongs to another committed run")
                try:
                    self._event(event)
                except Invalid as exc:
                    raise Corrupt(f"invalid attempt evidence at sequence {event.sequence}: {exc}") from exc
                self.read_events += 1
        except Invalid as exc:
            raise Corrupt("attempt log could not be read") from exc
        for entry in self.entries.values():
            if entry.recovered_event is not None and entry.committed_generation is None:
                entry.reasons.append("recovery event has no matching visible commit")
        return self

    def summary(self, *, generation: int | None = None, limit: int = 100) -> dict[str, Any]:
        integer(limit, "maximum attempts to return", 1, 10_000)
        if generation is not None:
            integer(generation, "selected commit generation", 1, self.head_generation)
        visible = [
            item for item in self.entries.values()
            if generation is None or item.parent is not None and item.parent + 1 == generation
        ]
        visible.sort(key=lambda item: (
            self.head_generation + 1 if item.parent is None else item.parent,
            self.read_events + 1 if item.started is None else item.started,
            item.attempt_id,
        ))
        return {
            "head_generation": self.head_generation, "event_count": self.read_events,
            "attempts": [item.to_json() for item in visible[:limit]],
            "outcomes": dict(Counter(item.outcome for item in visible)),
            "discrepancies": sum(bool(item.reasons) for item in visible),
            "truncated": len(visible) > limit,
        }
