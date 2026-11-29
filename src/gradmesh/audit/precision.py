"""Optional high-precision reference for cancellation-sensitive training traces."""

from decimal import Decimal, DecimalException, localcontext
from typing import TypeAlias

from ..codec import integer
from ..data import Dataset, Sample, Window
from ..errors import Invalid, MeshError
from ..trainer.model import LossSpec, ModelSpec
from ..trainer.state import TrainingState
from .reference import Expected, ReferenceRunner, _stable_coverage

DVector: TypeAlias = tuple[Decimal, ...]
_ZERO = Decimal(0)
_ONE = Decimal(1)
_TWO = Decimal(2)


def _objective(loss: LossSpec, residual: Decimal) -> tuple[Decimal, Decimal]:
    if loss.kind == "squared":
        return residual * residual / _TWO, residual
    threshold = Decimal(loss.threshold)
    magnitude = abs(residual)
    if magnitude <= threshold:
        return residual * residual / _TWO, residual
    slope = threshold if residual >= _ZERO else -threshold
    return threshold * (magnitude - threshold / _TWO), slope


def _float_to_decimal(value: float) -> Decimal:
    return Decimal.from_float(float(value))


def _squash(value: Decimal) -> Decimal:
    # The exponent is nonpositive, so extreme activations do not overflow.
    magnitude = (-_TWO * abs(value)).exp()
    reduced = (_ONE - magnitude) / (_ONE + magnitude)
    return -reduced if value.is_signed() else reduced


def _linear(
    parameters: DVector, row: DVector, target: Decimal, weight: Decimal, loss: LossSpec,
) -> tuple[DVector, Decimal]:
    prediction = parameters[-1] + sum((a * b for a, b in zip(parameters[:-1], row, strict=True)), _ZERO)
    residual = prediction - target
    unweighted, derivative = _objective(loss, residual)
    upstream = weight * derivative
    parts = tuple(upstream * item for item in (*row, _ONE))
    return parts, weight * unweighted


def _mlp(
    spec: ModelSpec, parameter: DVector, row: DVector, target: Decimal,
    weight: Decimal, loss: LossSpec,
) -> tuple[DVector, Decimal]:
    width, hidden = spec.width, spec.hidden
    bias = width * hidden
    output = bias + hidden
    activations = []
    for index in range(hidden):
        incoming = parameter[index * width : (index + 1) * width]
        offset = parameter[bias + index]
        activation = sum((x * w for x, w in zip(row, incoming, strict=True)), offset)
        activations.append(_squash(activation))

    residual = parameter[-1] - target
    for index, activation in enumerate(activations):
        residual += activation * parameter[output + index]
    _, derivative = _objective(loss, residual)
    factor = weight * derivative
    back = []
    for index, value in enumerate(activations):
        back.append(factor * parameter[output + index] * (_ONE - value * value))
    incoming = tuple(back[index] * feature for index in range(hidden) for feature in row)
    upper = tuple(value * factor for value in activations)
    return (*incoming, *back, *upper, factor), weight * _objective(loss, residual)[0]


def _features(sample: Sample, width: int) -> DVector:
    values = [_ZERO] * width
    for column, signal in sample.features:
        values[column] = _float_to_decimal(signal)
    return tuple(values)


def decimal_terms(
    spec: ModelSpec, parameters: DVector, sample: Sample, loss: LossSpec | None = None,
) -> tuple[DVector, Decimal]:
    loss = LossSpec() if loss is None else loss
    if not sample.weight:
        return (_ZERO,) * len(parameters), _ZERO
    row = _features(sample, spec.width)
    target = _float_to_decimal(sample.target)
    mass = _float_to_decimal(sample.weight)
    if spec.kind == "linear":
        return _linear(parameters, row, target, mass, loss)
    return _mlp(spec, parameters, row, target, mass, loss)


class PrecisionReference(ReferenceRunner):
    """Uses Decimal throughout one step, rounding only the resulting float64 state."""

    def __init__(self, dataset: Dataset, *, precision: int = 64, atol: float = 1e-10, rtol: float = 1e-9):
        super().__init__(dataset, atol=atol, rtol=rtol)
        self.precision = integer(precision, "reference precision", 24, 200)

    def _update(self, state: TrainingState, window: Window) -> Expected:
        with localcontext() as context:
            context.prec = self.precision
            try:
                return self._decimal_step(state, window)
            except (DecimalException, OverflowError) as exc:
                raise MeshError(f"decimal reference cannot represent step {state.step + 1}") from exc

    def _decimal_step(self, state: TrainingState, window: Window) -> Expected:
        model = state.plan.model
        count = model.parameter_count
        parameters = tuple(map(_float_to_decimal, state.parameters))
        accumulated = [_ZERO] * count
        total_weight = _ZERO
        total_loss = _ZERO
        seen = active = 0
        for ticket in window.tickets:
            sample = self.dataset.records[ticket.sample_id]
            seen += 1
            if not sample.weight:
                continue
            active += 1
            total_weight += _float_to_decimal(sample.weight)
            contribution, loss_value = decimal_terms(model, parameters, sample, state.plan.loss)
            total_loss += loss_value
            for coordinate, value in enumerate(contribution):
                accumulated[coordinate] += value
        coverage = _stable_coverage(window)
        if not total_weight:
            next_state = TrainingState(
                state.run_id, state.plan, window.end, state.step, state.weight_seen,
                state.parameters, state.velocity,
            )
            return Expected(next_state, seen, active, 0.0, None, (0.0,) * count, coverage)
        optimizer = state.plan.optimizer
        mu = _float_to_decimal(optimizer.momentum)
        eta = _float_to_decimal(optimizer.rate)
        gradient = tuple(value / total_weight for value in accumulated)
        velocity = tuple(
            _float_to_decimal(prior) * mu + value
            for prior, value in zip(state.velocity, gradient, strict=True)
        )
        theta = tuple(prior - eta * update for prior, update in zip(parameters, velocity, strict=True))
        weight_seen = _float_to_decimal(state.weight_seen) + total_weight
        update = TrainingState(
            state.run_id, state.plan, window.end, state.step + 1, float(weight_seen),
            tuple(map(float, theta)), tuple(map(float, velocity)),
        )
        return Expected(
            update, seen, active, float(total_weight), float(total_loss / total_weight),
            tuple(map(float, gradient)), coverage,
        )
