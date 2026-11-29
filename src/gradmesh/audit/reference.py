"""Independent dense single-process trainer and per-field equivalence checks."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum, isfinite, tanh
from typing import Any

from ..checkpoint import Snapshot, SnapshotRef, SnapshotStore
from ..data import Cursor, Dataset, DatasetHistory, Sample, SampleTicket, Window
from ..errors import Corrupt, Invalid
from ..trainer.model import ModelSpec
from ..trainer.state import TrainingPlan, TrainingState


def _order_key(seed: int, epoch: int, row: str) -> tuple[bytes, str]:
    key = json.dumps([seed, epoch, row], separators=(",", ":"), ensure_ascii=False).encode()
    return sha256(key).digest(), row


def _stable_coverage(window: Window) -> str:
    data = [
        [ticket.dataset, ticket.epoch, ticket.ordinal, ticket.sample_id]
        for microbatch in window.microbatches for ticket in microbatch
    ]
    return sha256(json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def reference_window(source: Dataset | DatasetHistory, plan: TrainingPlan, cursor: Cursor) -> Window | None:
    dataset = source.at_cursor(cursor) if isinstance(source, DatasetHistory) else source
    if cursor.epoch == plan.epochs and cursor.ordinal == 0:
        return None
    if cursor.epoch >= plan.epochs or cursor.ordinal >= dataset.identity.count:
        raise Corrupt("reference cursor is outside its training plan")
    ids = sorted(dataset.records, key=lambda label: _order_key(plan.seed, cursor.epoch, label))
    end = min(len(ids), cursor.ordinal + plan.window_size)
    parts = tuple(
        tuple(SampleTicket(dataset.identity.fingerprint, cursor.epoch, index, ids[index])
              for index in range(first, min(first + plan.microbatch_size, end)))
        for first in range(cursor.ordinal, end, plan.microbatch_size)
    )
    next_cursor = Cursor(cursor.epoch + 1, 0) if end == len(ids) else Cursor(cursor.epoch, end)
    return Window(cursor, next_cursor, parts)


def dense_row(sample: Sample, width: int) -> tuple[float, ...]:
    values = [0.0] * width
    for index, value in sample.features:
        values[index] = value
    return tuple(values)


def _dense_hidden(spec: ModelSpec, params: tuple[float, ...], row: tuple[float, ...]) -> tuple[float, ...]:
    width, n = spec.width, spec.hidden
    return tuple(tanh(fsum([
        params[width * n + i], *(params[i * width + j] * row[j] for j in range(width)),
    ])) for i in range(n))


def score(spec: ModelSpec, parameters: tuple[float, ...], sample: Sample) -> float:
    row = dense_row(sample, spec.width)
    if spec.kind == "linear":
        return fsum([parameters[-1], *(parameters[j] * row[j] for j in range(spec.width))])
    hidden = _dense_hidden(spec, parameters, row)
    output_start = spec.width * spec.hidden + spec.hidden
    return fsum([parameters[-1], *(parameters[output_start + i] * value for i, value in enumerate(hidden))])


def sample_gradient(
    spec: ModelSpec, parameters: tuple[float, ...], sample: Sample,
) -> tuple[tuple[float, ...], float]:
    if not sample.weight:
        return (0.0,) * len(parameters), 0.0
    row = dense_row(sample, spec.width)
    residual = score(spec, parameters, sample) - sample.target
    error = 0.5 * sample.weight * residual**2
    multiplier = sample.weight * residual
    if spec.kind == "linear":
        return tuple(value * multiplier for value in (*row, 1.0)), error

    hidden = _dense_hidden(spec, parameters, row)
    upper = spec.width * spec.hidden + spec.hidden
    weighted_delta = tuple(
        multiplier * (1 - node**2) * parameters[upper + index]
        for index, node in enumerate(hidden)
    )
    gradient = [coefficient * value for coefficient in weighted_delta for value in row]
    gradient.extend(weighted_delta)
    gradient.extend(multiplier * value for value in hidden)
    gradient.append(multiplier)
    return tuple(gradient), error


def finite_difference(
    spec: ModelSpec, parameters: tuple[float, ...], sample: Sample, *, epsilon: float = 1e-6,
) -> tuple[float, ...]:
    if not isfinite(epsilon) or not 0 < epsilon <= 0.1 or len(parameters) > 1024:
        raise Invalid("finite differences require a small model and a positive finite epsilon")
    values = list(parameters)
    gradient = []
    for index, original in enumerate(parameters):
        values[index] = original + epsilon
        ahead = score(spec, tuple(values), sample) - sample.target
        values[index] = original - epsilon
        behind = score(spec, tuple(values), sample) - sample.target
        values[index] = original
        gradient.append(0.5 * sample.weight * (ahead**2 - behind**2) / (2 * epsilon))
    return tuple(gradient)


@dataclass(frozen=True, slots=True)
class Expected:
    state: TrainingState
    count: int
    active: int
    weight: float
    loss: float | None
    gradient: tuple[float, ...]
    coverage: str


def reference_update(source: Dataset | DatasetHistory, state: TrainingState, window: Window) -> Expected:
    dataset = source.at_cursor(window.start) if isinstance(source, DatasetHistory) else source
    rows = [dataset.records[ticket.sample_id] for ticket in window.tickets]
    weight = fsum(sample.weight for sample in rows)
    active = sum(sample.weight > 0 for sample in rows)
    coverage = _stable_coverage(window)
    model = state.plan.model
    if not weight:
        return Expected(
            TrainingState(state.run_id, state.plan, window.end, state.step, state.weight_seen,
                          state.parameters, state.velocity),
            len(rows), 0, 0.0, None, (0.0,) * model.parameter_count, coverage,
        )
    examples = [sample_gradient(model, state.parameters, sample) for sample in rows]
    gradient = tuple(fsum(column) / weight for column in zip(*(gradient for gradient, _ in examples), strict=True))
    loss = fsum(error for _, error in examples) / weight
    mu = state.plan.optimizer.momentum
    eta = state.plan.optimizer.rate
    v_next, theta_next = [], []
    for index, slope in enumerate(gradient):
        velocity = state.velocity[index] * mu + slope
        v_next.append(velocity)
        theta_next.append(state.parameters[index] - eta * velocity)
    return Expected(
        TrainingState(state.run_id, state.plan, window.end, state.step + 1, state.weight_seen + weight,
                      tuple(theta_next), tuple(v_next)),
        len(rows), active, weight, loss, gradient, coverage,
    )


@dataclass(frozen=True, slots=True)
class Difference:
    generation: int
    step: int
    field: str
    tensor: str | None
    coordinate: tuple[int, ...] | None
    expected: Any
    actual: Any

    def to_json(self) -> dict[str, Any]:
        return {
            "generation": self.generation, "step": self.step, "field": self.field,
            "tensor": self.tensor, "coordinate": self.coordinate, "expected": self.expected, "actual": self.actual,
        }

    def __str__(self) -> str:
        address = self.field if self.tensor is None else f"{self.field}:{self.tensor}{self.coordinate}"
        return f"generation {self.generation}, step {self.step}, {address}: expected {self.expected!r}, got {self.actual!r}"


class ReferenceRunner:
    def __init__(
        self, source: Dataset | DatasetHistory, *, atol: float = 1e-10, rtol: float = 1e-9,
    ):
        if not all(isfinite(value) and value >= 0 for value in (atol, rtol)):
            raise Invalid("reference tolerances must be finite and nonnegative")
        self.source = source
        self.atol = atol
        self.rtol = rtol

    @property
    def dataset(self) -> Dataset:
        return self.source.base if isinstance(self.source, DatasetHistory) else self.source

    def _dataset_for(self, cursor: Cursor) -> Dataset:
        return self.source.at_cursor(cursor) if isinstance(self.source, DatasetHistory) else self.source

    def _approx(self, actual: float | None, expected: float | None) -> bool:
        if actual is None or expected is None:
            return actual is expected
        return abs(actual - expected) <= self.atol + self.rtol * abs(expected)

    def _update(self, state: TrainingState, window: Window) -> Expected:
        return reference_update(self.source, state, window)

    def compare(self, store: SnapshotStore, *, head: SnapshotRef | None = None) -> Difference | None:
        target = store.head() if head is None else head
        if target is None:
            raise Invalid("reference requires a committed workspace")
        chain = []
        cursor = target
        while cursor is not None:
            chain.append(cursor)
            cursor = store.manifest(cursor).parent
        previous = store.open(chain[-1])
        if previous is None:
            raise Corrupt("genesis disappeared")
        state = previous.state
        self._dataset_for(state.cursor).identity  # validate the base revision is present
        for mark in reversed(chain[:-1]):
            current = store.open(mark)
            if current is None:
                raise Corrupt("intermediate snapshot disappeared")
            current.validate_parent(previous)
            if current.receipt is None:
                # A data-lineage boundary changes only the plan's dataset identity.
                if current.state.cursor != state.cursor or current.state.step != state.step:
                    return Difference(mark.generation, current.state.step, "window", None, None,
                                      state.cursor.to_json(), current.state.cursor.to_json())
                state = current.state
                previous = current
                continue
            window = reference_window(self.source, state.plan, state.cursor)
            if window is None:
                return Difference(mark.generation, current.state.step, "window", None, None, None, current.state.cursor.to_json())
            expected = self._update(state, window)
            diff = self.compare_window(current, expected)
            if diff is not None:
                return diff
            state = expected.state
            previous = current
        return None

    def compare_window(self, current: Snapshot, expected: Expected) -> Difference | None:
        actual = current.state
        receipt = current.receipt
        if receipt is None:
            raise Corrupt("a reference window has no actual receipt")
        exact = {
            "cursor": (actual.cursor.to_json(), expected.state.cursor.to_json()),
            "optimizer_step": (actual.step, expected.state.step),
            "sample_count": (receipt.count, expected.count),
            "active_samples": (receipt.active, expected.active),
            "coverage": (receipt.coverage_sha256, expected.coverage),
        }
        for field, (observed, target_value) in exact.items():
            if observed != target_value:
                return Difference(current.ref.generation, actual.step, field, None, None, target_value, observed)
        if receipt.dataset is not None:
            wanted = self._dataset_for(receipt.start).identity.fingerprint
            if receipt.dataset != wanted:
                return Difference(current.ref.generation, actual.step, "dataset", None, None,
                                  wanted, receipt.dataset)
        scalars = {
            "weight_seen": (actual.weight_seen, expected.state.weight_seen),
            "weight": (receipt.weight, expected.weight),
            "loss_before_update": (receipt.loss, expected.loss),
        }
        for field, (observed, target_value) in scalars.items():
            if not self._approx(observed, target_value):
                return Difference(current.ref.generation, actual.step, field, None, None, target_value, observed)
        vectors = {
            "parameters": (actual.parameters, expected.state.parameters),
            "velocity": (actual.velocity, expected.state.velocity),
            "gradient": (receipt.gradient, expected.gradient),
        }
        layout = actual.plan.model.layout
        for field, (observed, target_value) in vectors.items():
            for index, (left, right) in enumerate(zip(observed, target_value, strict=True)):
                if not self._approx(left, right):
                    tensor, location = layout.coordinate(index)
                    return Difference(current.ref.generation, actual.step, field, tensor, location, right, left)
        return None
