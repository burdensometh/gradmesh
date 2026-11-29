"""Independent per-sample evidence for one committed gradient coordinate."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import fsum
from typing import Any

from ..checkpoint import Snapshot, SnapshotStore
from ..codec import integer, name
from ..data import Dataset, DatasetHistory, SampleTicket, ShardLedger, Window
from ..errors import Corrupt, Invalid
from ..trainer.layout import ParameterLayout
from .precision import decimal_terms
from .receipt import ReceiptReader
from .reference import _stable_coverage, reference_window, sample_gradient


@dataclass(frozen=True, slots=True)
class Coordinate:
    name: str
    address: tuple[int, ...]
    flat: int

    @classmethod
    def resolve(cls, layout: ParameterLayout, tensor: str, address: tuple[int, ...]) -> "Coordinate":
        label = name(tensor, "tensor name")
        for item in layout.segments:
            if item.name != label:
                continue
            if len(address) != len(item.shape):
                raise Invalid("coordinate rank does not match the tensor")
            offset = 0
            for index, size in zip(address, item.shape, strict=True):
                offset = offset * size + integer(index, "coordinate index", 0, size - 1)
            return cls(label, address, item.offset + offset)
        raise Invalid(f"model has no tensor named {label}")

    def to_json(self) -> dict[str, Any]:
        return {"tensor": self.name, "coordinate": list(self.address), "index": self.flat}


@dataclass(frozen=True, slots=True)
class SampleTerm:
    ticket: SampleTicket
    microbatch: int
    rank: int
    weight: float
    gradient_term: float
    loss_term: float

    def to_json(self) -> dict[str, Any]:
        return {
            "epoch": self.ticket.epoch, "ordinal": self.ticket.ordinal, "sample": self.ticket.sample_id,
            "microbatch": self.microbatch, "rank": self.rank, "weight": self.weight,
            "gradient_numerator": self.gradient_term, "loss_numerator": self.loss_term,
        }


@dataclass(frozen=True, slots=True)
class GradientExplanation:
    before: Snapshot
    committed: Snapshot
    coordinate: Coordinate
    terms: tuple[SampleTerm, ...]
    reference: float
    numerator: float
    weight: float
    decimal_numerator: str | None

    def to_json(self, *, limit: int) -> dict[str, Any]:
        index = self.coordinate.flat
        receipt = self.committed.receipt
        if receipt is None:
            raise Corrupt("cannot explain a genesis optimizer state")
        state = self.committed.state
        previous = self.before.state
        return {
            "generation": self.committed.ref.generation, "step": state.step,
            "parent": self.before.ref.to_json(), "group_epoch": receipt.group_epoch,
            "weights_sha256": self.before.manifest.state_digest,
            "coordinate": self.coordinate.to_json(), "sample_weight": self.weight,
            "reference_numerator": self.numerator, "decimal_numerator": self.decimal_numerator,
            "reference_gradient": self.reference, "committed_gradient": receipt.gradient[index],
            "gradient_delta": receipt.gradient[index] - self.reference,
            "before": {"parameter": previous.parameters[index], "velocity": previous.velocity[index]},
            "after": {"parameter": state.parameters[index], "velocity": state.velocity[index]},
            "sample_count": len(self.terms), "terms_truncated": len(self.terms) > limit,
            "terms": [item.to_json() for item in self.terms[:limit]],
        }


class GradientExplainer:
    def __init__(self, source: Dataset | DatasetHistory, store: SnapshotStore):
        self.source = source
        self.store = store

    def _dataset_at(self, window: Window) -> Dataset:
        if isinstance(self.source, DatasetHistory):
            return self.source.at_cursor(window.start)
        return self.source

    def _parent_and_window(self, chosen: Snapshot) -> tuple[Snapshot, Window]:
        link = chosen.manifest.parent
        receipt = chosen.receipt
        if link is None or receipt is None:
            raise Invalid("gradient explanation requires an applied or skipped generation")
        parent = self.store.open(link)
        if parent is None:
            raise Corrupt("unable to load the explanation's input state")
        chosen.validate_parent(parent)
        state = parent.state
        window = reference_window(self.source, state.plan, state.cursor)
        if (
            window is None or window.end != receipt.end or window.sample_count != receipt.count
            or _stable_coverage(window) != receipt.coverage_sha256
        ):
            raise Corrupt("receipt has no equivalent deterministic window")
        return parent, window

    def _terms(self, parent: Snapshot, window: Window, coordinate: Coordinate, ranks: int) -> tuple[SampleTerm, ...]:
        plan = parent.state.plan
        dataset = self._dataset_at(window)
        sharder = ShardLedger()
        output: list[SampleTerm] = []
        for index, batch in enumerate(window.microbatches):
            for partition in sharder.assign(batch, ranks, dataset):
                for ticket in partition.tickets:
                    row = dataset.records[ticket.sample_id]
                    gradient, loss = sample_gradient(plan.model, parent.state.parameters, row)
                    output.append(SampleTerm(ticket, index, partition.rank, row.weight, gradient[coordinate.flat], loss))
        return tuple(output)

    def _decimal(self, parent: Snapshot, window: Window, coordinate: Coordinate, precision: int) -> str:
        integer(precision, "decimal precision", 24, 200)
        dataset = self._dataset_at(window)
        with localcontext() as context:
            context.prec = precision
            parameters = tuple(Decimal.from_float(float(value)) for value in parent.state.parameters)
            numerator = sum((
                decimal_terms(parent.state.plan.model, parameters, dataset.records[ticket.sample_id])[0][coordinate.flat]
                for ticket in window.tickets
            ), Decimal(0))
            return str(numerator)

    def explain(
        self, *, generation: int, tensor: str, address: tuple[int, ...], precision: int | None = None,
    ) -> GradientExplanation:
        chosen = ReceiptReader(self.store).at(generation=generation)
        if chosen.receipt is None:
            raise Invalid("generation zero has no gradient to explain")
        parent, window = self._parent_and_window(chosen)
        coordinate = Coordinate.resolve(parent.state.plan.model.layout, tensor, address)
        terms = self._terms(parent, window, coordinate, chosen.receipt.workers)
        weight = fsum(term.weight for term in terms)
        numerator = fsum(term.gradient_term for term in terms)
        reference = numerator / weight if weight else 0.0
        decimal = None if precision is None else self._decimal(parent, window, coordinate, precision)
        return GradientExplanation(parent, chosen, coordinate, terms, reference, numerator, weight, decimal)
