"""Persisted explicit sample order for each training epoch.

By default GradMesh derives an epoch's order implicitly from the dataset
identity and shuffle seed (the ``sha256-tickets-v1`` contract).  This module
adds an optional, durable workspace plan (``order.v1.json``) that pins an
explicit order for each governed epoch.  The plan is pure scheduling input: it
never touches ``HEAD``, committed snapshots, or step receipts, so an existing
v1 workspace keeps working unchanged whether or not the file is present.

A plan has two parts:

``rule`` / ``first_epoch``
    Epochs before ``first_epoch`` keep the legacy implicit order.  Epochs from
    ``first_epoch`` onwards follow ``rule`` unless an explicit order is stored.

``epochs``
    Frozen explicit orders.  An order stored here always wins over the plan
    rule, which makes the plan authoritative even if the implementation that
    originally derived an order changes later.  Migration and a fresh
    appearance run both materialize every governed epoch here, so nothing is
    derived mid-run.

Migration freezes the currently unfinished epoch with its legacy order so the
already-consumed cursor positions and receipts remain valid, and only applies
the new rule to subsequent epochs.  Generation (deriving a plan in memory) and
registration (one atomic durable write) are separate operations, so a process
that exits in between simply resumes along the authoritative ``HEAD`` cursor.
Migration never trains, so repeating it cannot consume extra sample tickets.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..codec import atomic_write, decode, encoded, expect_digest, fields, integer, limited_read, name, object_digest
from ..errors import Conflict, Corrupt, Invalid
from .dataset import MAX_ROWS, Dataset

ORDER_FILE = "order.v1.json"
MAX_ORDER_BYTES = 64 * 1024 * 1024
MAX_EPOCH = 1_000_000

# Epoch order rules.  A stored order is either a frozen legacy order (the
# epoch that was unfinished at migration time) or the appearance rule used for
# later epochs.  Both are explicit and immutable once written.
LEGACY_RULE = "sha256-tickets-v1"
APPEARANCE_RULE = "appearance-v1"
ORDER_RULES = (LEGACY_RULE, APPEARANCE_RULE)
# Rules a workspace plan may select for epochs it does not pin explicitly.
PLAN_RULES = (APPEARANCE_RULE,)


def legacy_order(dataset: Dataset, seed: int, epoch: int) -> tuple[str, ...]:
    """The pre-plan v1 order: seeded digest, breaking ties by sample ID."""
    integer(seed, "order seed")
    integer(epoch, "order epoch", 0, MAX_EPOCH)
    return tuple(sorted(
        dataset.records,
        key=lambda key: (object_digest([seed, epoch, key]), key),
    ))


def appearance_order(dataset: Dataset) -> tuple[str, ...]:
    """The order in which records appear in the v1 records file."""
    return tuple(dataset.records)


def validate_order(dataset: Dataset, samples: tuple[str, ...], label: str) -> tuple[str, ...]:
    if len(samples) != dataset.identity.count:
        raise Invalid(f"{label} must list every sample exactly once")
    if len(set(samples)) != len(samples):
        raise Invalid(f"{label} repeats a sample")
    for sample_id in samples:
        if sample_id not in dataset.records:
            raise Invalid(f"{label} names an unknown sample")
    return samples


@dataclass(frozen=True, slots=True)
class EpochOrder:
    """An explicit, immutable order for one epoch."""

    epoch: int
    rule: str
    samples: tuple[str, ...]

    def __post_init__(self) -> None:
        integer(self.epoch, "epoch order", 0, MAX_EPOCH)
        name(self.rule, "epoch order rule")
        if self.rule not in ORDER_RULES:
            raise Invalid(f"unknown epoch order rule {self.rule}")
        if not isinstance(self.samples, tuple) or not 1 <= len(self.samples) <= MAX_ROWS:
            raise Invalid("epoch order samples are outside v1 bounds")
        if len(set(self.samples)) != len(self.samples):
            raise Invalid("epoch order repeats a sample")
        for sample_id in self.samples:
            name(sample_id, "epoch order sample")

    def to_v1(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "rule": self.rule, "samples": list(self.samples)}

    @classmethod
    def from_v1(cls, value: Any) -> "EpochOrder":
        raw = fields(value, ("epoch", "rule", "samples"), "epoch order")
        samples = raw["samples"]
        if not isinstance(samples, list):
            raise Invalid("epoch order samples must be an array")
        return cls(raw["epoch"], raw["rule"], tuple(samples))


@dataclass(frozen=True, slots=True)
class OrderPlan:
    """A run-scoped explicit ordering contract stored in the workspace."""

    run_id: str
    dataset: str
    seed: int
    rule: str
    first_epoch: int
    epochs: Mapping[int, EpochOrder] = field(default_factory=dict)

    def __post_init__(self) -> None:
        name(self.run_id, "order run identity")
        expect_digest(self.dataset, "order dataset identity")
        integer(self.seed, "order seed")
        name(self.rule, "order rule")
        if self.rule not in PLAN_RULES:
            raise Invalid(f"unknown plan order rule {self.rule}")
        integer(self.first_epoch, "first explicit epoch", 0, MAX_EPOCH)
        for epoch, order in self.epochs.items():
            if not isinstance(epoch, int) or epoch != order.epoch:
                raise Invalid("order map key disagrees with its epoch")

    def to_v1(self) -> dict[str, Any]:
        return {
            "version": 1, "run_id": self.run_id, "dataset": self.dataset, "seed": self.seed,
            "rule": self.rule, "first_epoch": self.first_epoch,
            "epochs": [order.to_v1() for order in sorted(self.epochs.values(), key=lambda item: item.epoch)],
        }

    @classmethod
    def from_v1(cls, value: Any) -> "OrderPlan":
        raw = fields(
            value, ("version", "run_id", "dataset", "seed", "rule", "first_epoch", "epochs"), "order plan",
        )
        integer(raw["version"], "order plan version", 1, 1)
        rows = raw["epochs"]
        if not isinstance(rows, list) or len(rows) > MAX_EPOCH + 1:
            raise Invalid("order plan epochs are outside v1 bounds")
        epochs: dict[int, EpochOrder] = {}
        for row in rows:
            order = EpochOrder.from_v1(row)
            if order.epoch in epochs:
                raise Invalid("order plan repeats an epoch")
            epochs[order.epoch] = order
        return cls(raw["run_id"], raw["dataset"], raw["seed"], raw["rule"], raw["first_epoch"], epochs)

    def check_binding(
        self, dataset: Dataset, *, run_id: str | None = None, seed: int | None = None,
    ) -> None:
        if self.dataset != dataset.identity.fingerprint:
            raise Corrupt("order plan belongs to a different dataset")
        if run_id is not None and self.run_id != run_id:
            raise Corrupt("order plan belongs to a different run")
        if seed is not None and self.seed != seed:
            raise Corrupt("order plan belongs to a different shuffle seed")

    def validate(self, dataset: Dataset) -> None:
        self.check_binding(dataset)
        for epoch, order in self.epochs.items():
            validate_order(dataset, order.samples, f"epoch {epoch} order")
            if order.rule == LEGACY_RULE:
                expected = legacy_order(dataset, self.seed, epoch)
                if order.samples != expected:
                    raise Invalid(f"epoch {epoch} legacy order does not match its seed")
            elif order.rule == APPEARANCE_RULE:
                if order.samples != appearance_order(dataset):
                    raise Invalid(f"epoch {epoch} appearance order does not match the records file")

    def ids(self, epoch: int, dataset: Dataset) -> tuple[str, ...]:
        """Resolve one epoch's full sample sequence, stored order first."""
        stored = self.epochs.get(epoch)
        if stored is not None:
            return stored.samples
        if epoch >= self.first_epoch and self.rule == APPEARANCE_RULE:
            return appearance_order(dataset)
        return legacy_order(dataset, self.seed, epoch)


def read_order_plan(root: Path) -> OrderPlan | None:
    path = root / ORDER_FILE
    try:
        raw = limited_read(path, MAX_ORDER_BYTES)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise Corrupt(f"cannot read order plan: {exc}") from exc
    try:
        return OrderPlan.from_v1(decode(raw))
    except Invalid as exc:
        raise Corrupt(f"cannot decode order plan: {exc}") from exc


def write_order_plan(root: Path, plan: OrderPlan) -> None:
    if not root.is_dir():
        raise Invalid(f"order plan workspace does not exist: {root}")
    atomic_write(root / ORDER_FILE, encoded(plan.to_v1()))


def initial_order_plan(*, run_id: str, dataset: Dataset, seed: int, epochs: int, rule: str) -> OrderPlan:
    """A plan for a fresh run that has consumed nothing yet.

    Every epoch is materialized eagerly so the plan is complete and static from
    the first window; no order is ever derived mid-run.
    """
    integer(epochs, "order plan epochs", 1, MAX_EPOCH)
    if rule not in PLAN_RULES:
        raise Invalid(f"unknown plan order rule {rule}")
    stored: dict[int, EpochOrder] = {}
    if rule == APPEARANCE_RULE:
        samples = appearance_order(dataset)
        for epoch in range(epochs):
            stored[epoch] = EpochOrder(epoch, APPEARANCE_RULE, samples)
    plan = OrderPlan(run_id, dataset.identity.fingerprint, seed, rule, 0, stored)
    plan.validate(dataset)
    return plan


@dataclass(frozen=True, slots=True)
class MigrationProposal:
    """An in-memory migration plan that is not yet durable."""

    plan: OrderPlan
    frozen_epoch: int | None
    head: Any
    already_registered: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "order": self.plan.to_v1(), "frozen_epoch": self.frozen_epoch,
            "already_registered": self.already_registered,
        }


def _migration_from_state(state: Any, dataset: Dataset, rule: str) -> tuple[OrderPlan, int | None]:
    state.plan.check_dataset(dataset)
    cursor = state.cursor
    epochs = state.plan.epochs
    seed = state.plan.seed
    frozen: int | None = None
    stored: dict[int, EpochOrder] = {}
    if cursor.epoch >= epochs:
        # The run is complete; there is no unfinished epoch to preserve.
        first_epoch = epochs
    else:
        # The epoch the cursor is inside is currently unfinished.  Freeze it
        # with the exact legacy order it has been following so its already
        # consumed positions and committed receipts stay valid byte-for-byte.
        frozen = cursor.epoch
        first_epoch = cursor.epoch + 1
        stored[frozen] = EpochOrder(frozen, LEGACY_RULE, legacy_order(dataset, seed, frozen))
    # Materialize every governed epoch up front.  The coordinator, workers and
    # audits then read one complete, static plan; nothing is derived mid-run.
    if rule == APPEARANCE_RULE:
        samples = appearance_order(dataset)
        for epoch in range(first_epoch, epochs):
            stored[epoch] = EpochOrder(epoch, APPEARANCE_RULE, samples)
    plan = OrderPlan(state.run_id, dataset.identity.fingerprint, seed, rule, first_epoch, stored)
    plan.validate(dataset)
    return plan, frozen


def propose_order_migration(
    store: Any, dataset: Dataset, *, rule: str = APPEARANCE_RULE,
) -> MigrationProposal:
    """Derive the migration plan without writing anything durable."""
    if rule not in PLAN_RULES:
        raise Invalid(f"unknown plan order rule {rule}")
    head = store.open()
    if head is None:
        raise Invalid("order migration requires a committed workspace")
    existing = read_order_plan(store.root)
    if existing is not None:
        existing.validate(dataset)
        existing.check_binding(dataset, run_id=head.state.run_id, seed=head.state.plan.seed)
        if existing.rule != rule:
            raise Conflict("workspace already has a different order rule")
        return MigrationProposal(existing, None, head.ref, True)
    plan, frozen = _migration_from_state(head.state, dataset, rule)
    return MigrationProposal(plan, frozen, head.ref, False)


def register_order_migration(store: Any, proposal: MigrationProposal) -> OrderPlan:
    """Atomically register a proposal, refusing to race a changed HEAD."""
    with store.writer():
        current = store.head()
        if current != proposal.head:
            raise Conflict("HEAD changed after the migration plan was generated")
        existing = read_order_plan(store.root)
        if existing is not None:
            if existing != proposal.plan:
                raise Corrupt("workspace already contains a different order plan")
            return existing
        write_order_plan(store.root, proposal.plan)
    return proposal.plan


def migrate_order(
    store: Any, dataset: Dataset, *, rule: str = APPEARANCE_RULE,
) -> MigrationProposal:
    """Generate and register a migration; idempotent on an existing plan."""
    proposal = propose_order_migration(store, dataset, rule=rule)
    register_order_migration(store, proposal)
    return proposal


class OrderSchedule:
    """Resolves epoch orders once, identically for coordinator, workers, audit.

    ``plan`` may be given directly (an in-memory coordinator plan) or loaded
    lazily from ``root`` (a workspace directory containing ``order.v1.json``).
    When ``root`` is set the plan is re-read on every epoch transition, so a
    worker or a read-only audit always observes the same durable plan the
    coordinator planned its windows from.  Resolved orders are cached per epoch
    so a given epoch is never re-derived within a process.
    """

    def __init__(
        self, dataset: Dataset, *, seed: int, plan: OrderPlan | None = None,
        root: Path | None = None, run_id: str | None = None,
    ):
        integer(seed, "schedule seed")
        self.dataset = dataset
        self.seed = seed
        self.root = root
        self.run_id = run_id
        self._plan = plan
        self._epoch: int | None = None
        self._ids: tuple[str, ...] = ()
        if plan is not None:
            plan.check_binding(dataset, run_id=run_id, seed=seed)

    def _refresh(self) -> None:
        if self.root is None:
            return
        plan = read_order_plan(self.root)
        if plan is not None:
            plan.check_binding(self.dataset, run_id=self.run_id, seed=self.seed)
        self._plan = plan

    @property
    def plan(self) -> OrderPlan | None:
        self._refresh()
        return self._plan

    def ids(self, epoch: int) -> tuple[str, ...]:
        integer(epoch, "schedule epoch", 0, MAX_EPOCH)
        if self._epoch == epoch:
            return self._ids
        self._refresh()
        plan = self._plan
        samples = legacy_order(self.dataset, self.seed, epoch) if plan is None else plan.ids(epoch, self.dataset)
        validate_order(self.dataset, samples, f"epoch {epoch} order")
        self._epoch = epoch
        self._ids = samples
        return samples
