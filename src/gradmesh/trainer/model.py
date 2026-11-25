"""Forward and backward CPU paths for weighted linear and tanh MLP regression."""

from dataclasses import dataclass
from math import isfinite, tanh
from typing import Any

from ..codec import fields, integer, object_digest
from ..data.dataset import MAX_WIDTH, Sample
from ..errors import Invalid, MeshError
from .layout import MAX_PARAMETERS, ParameterLayout, Segment


@dataclass(frozen=True, slots=True)
class ModelSpec:
    kind: str
    width: int
    hidden: int = 0

    def __post_init__(self) -> None:
        integer(self.width, "model feature width", 1, MAX_WIDTH)
        if self.kind == "linear":
            integer(self.hidden, "linear hidden width", 0, 0)
        elif self.kind == "tanh-mlp":
            integer(self.hidden, "MLP hidden width", 1, 64)
        else:
            raise Invalid("model kind must be linear or tanh-mlp")
        if self.parameter_count > MAX_PARAMETERS:
            raise Invalid("model layout exceeds the parameter limit")

    @property
    def parameter_count(self) -> int:
        if self.kind == "linear":
            return self.width + 1
        return self.width * self.hidden + 2 * self.hidden + 1

    @property
    def layout(self) -> ParameterLayout:
        width, hidden = self.width, self.hidden
        if self.kind == "linear":
            return ParameterLayout((Segment("weight", (width,), 0), Segment("bias", (1,), width)))
        incoming = width * hidden
        return ParameterLayout((
            Segment("hidden.weight", (hidden, width), 0),
            Segment("hidden.bias", (hidden,), incoming),
            Segment("output.weight", (hidden,), incoming + hidden),
            Segment("output.bias", (1,), incoming + 2 * hidden),
        ))

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "width": self.width, "hidden": self.hidden}

    @classmethod
    def from_json(cls, value: Any) -> "ModelSpec":
        spec = fields(value, ("kind", "width", "hidden"), "model")
        return cls(spec["kind"], spec["width"], spec["hidden"])

    def initial_parameters(self, seed: int) -> tuple[float, ...]:
        if self.kind == "linear":
            return (0.0,) * self.parameter_count
        return tuple(
            (int(object_digest(["init-v1", seed, i])[:8], 16) / 2**32 - 0.5) * 0.3
            for i in range(self.parameter_count)
        )


@dataclass(frozen=True, slots=True)
class LocalGradient:
    values: tuple[float, ...]
    loss: float


class Kernel:
    def __init__(self, spec: ModelSpec, parameters: tuple[float, ...]):
        self.spec = spec
        self.parameters = spec.layout.validate_vector(parameters, "parameters")

    def evaluate(self, sample: Sample) -> LocalGradient:
        sample.validate_width(self.spec.width)
        gradient = [0.0] * self.spec.parameter_count
        loss = self.add(sample, gradient)
        return LocalGradient(tuple(gradient), loss)

    def add(self, sample: Sample, gradient: list[float]) -> float:
        if sample.weight == 0:
            return 0.0
        if self.spec.kind == "linear":
            loss = self._linear(sample, gradient)
        else:
            loss = self._mlp(sample, gradient)
        if not isfinite(loss):
            raise MeshError(f"loss became non-finite on sample {sample.sample_id}")
        return loss

    def _linear(self, sample: Sample, gradient: list[float]) -> float:
        parameters = self.parameters
        bias = self.spec.width
        predicted = parameters[bias]
        for feature, value in sample.features:
            predicted += parameters[feature] * value
        residual = predicted - sample.target
        upstream = sample.weight * residual
        for feature, value in sample.features:
            gradient[feature] += upstream * value
        gradient[bias] += upstream
        return 0.5 * upstream * residual

    def _mlp(self, sample: Sample, gradient: list[float]) -> float:
        width, hidden_count = self.spec.width, self.spec.hidden
        theta = self.parameters
        hidden_bias = width * hidden_count
        outgoing = hidden_bias + hidden_count
        output_bias = outgoing + hidden_count
        hidden = []
        predicted = theta[output_bias]
        for unit in range(hidden_count):
            value = theta[hidden_bias + unit]
            for col, signal in sample.features:
                value += theta[unit * width + col] * signal
            activation = tanh(value)
            hidden.append(activation)
            predicted += theta[outgoing + unit] * activation

        residual = predicted - sample.target
        scaled = sample.weight * residual
        gradient[output_bias] += scaled
        for unit, activation in enumerate(hidden):
            gradient[outgoing + unit] += scaled * activation
            backward = scaled * theta[outgoing + unit] * (1.0 - activation * activation)
            gradient[hidden_bias + unit] += backward
            for col, signal in sample.features:
                gradient[unit * width + col] += backward * signal
        return 0.5 * scaled * residual
