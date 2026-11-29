"""The durable training contract and the optimizer's immutable current state."""

from dataclasses import dataclass
from math import isfinite
from typing import Any

from ..codec import expect_digest, fields, integer, name, number, object_digest
from ..data import Cursor, Dataset
from ..errors import Invalid, MeshError
from .model import ModelSpec


@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    rate: float = 0.05
    momentum: float = 0.8

    def __post_init__(self) -> None:
        if number(self.rate, "learning rate") < 0 or not 0 <= number(self.momentum, "momentum") < 1:
            raise Invalid("learning rate must be nonnegative and momentum is in [0,1)")

    def to_json(self) -> dict[str, float]:
        return {"learning_rate": float(self.rate), "momentum": float(self.momentum)}

    @classmethod
    def from_json(cls, value: Any) -> "OptimizerSpec":
        optimizer = fields(value, ("learning_rate", "momentum"), "optimizer")
        return cls(number(optimizer["learning_rate"], "learning rate"), number(optimizer["momentum"], "momentum"))


@dataclass(frozen=True, slots=True)
class EmaSpec:
    """Optional exponential moving average of the committed parameters.

    The view is observation-only: forward/backward passes and the optimizer keep
    using the regular parameters and velocity. ``decay`` weights the previous
    average while each effective optimizer update contributes ``1 - decay``.
    """

    decay: float = 0.9

    def __post_init__(self) -> None:
        if not 0 <= number(self.decay, "EMA decay") < 1:
            raise Invalid("EMA decay must be in [0,1)")

    def to_json(self) -> dict[str, float]:
        return {"decay": float(self.decay)}

    @classmethod
    def from_json(cls, value: Any) -> "EmaSpec":
        raw = fields(value, ("decay",), "EMA settings")
        return cls(number(raw["decay"], "EMA decay"))

    def advance(self, previous: tuple[float, ...], parameters: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(
            self.decay * average + (1.0 - self.decay) * value
            for average, value in zip(previous, parameters, strict=True)
        )


@dataclass(frozen=True, slots=True)
class TrainingPlan:
    dataset: str
    model: ModelSpec
    optimizer: OptimizerSpec
    seed: int
    epochs: int
    window_size: int
    microbatch_size: int
    ema: EmaSpec | None = None

    def __post_init__(self) -> None:
        expect_digest(self.dataset, "training dataset")
        integer(self.seed, "training seed")
        integer(self.epochs, "epochs", 1, 1_000_000)
        integer(self.window_size, "window size", 1, 8192)
        integer(self.microbatch_size, "microbatch size", 1, self.window_size)
        if self.ema is not None and not isinstance(self.ema, EmaSpec):
            raise Invalid("EMA settings must use the EmaSpec contract")

    def check_dataset(self, dataset: Dataset) -> None:
        if dataset.identity.fingerprint != self.dataset or self.model.width != dataset.identity.width:
            raise Invalid("dataset identity or model width does not match this training plan")

    def to_json(self) -> dict[str, Any]:
        document = {
            "dataset": self.dataset, "model": self.model.to_json(), "optimizer": self.optimizer.to_json(),
            "seed": self.seed, "epochs": self.epochs, "window_size": self.window_size,
            "microbatch_size": self.microbatch_size,
        }
        if self.ema is not None:
            document["ema"] = self.ema.to_json()
        return document

    @classmethod
    def from_json(cls, value: Any) -> "TrainingPlan":
        raw = fields(
            value, ("dataset", "model", "optimizer", "seed", "epochs", "window_size", "microbatch_size"),
            "training plan", ("ema",),
        )
        ema_raw = raw.get("ema")
        return cls(
            raw["dataset"], ModelSpec.from_json(raw["model"]), OptimizerSpec.from_json(raw["optimizer"]),
            raw["seed"], raw["epochs"], raw["window_size"], raw["microbatch_size"],
            None if ema_raw is None else EmaSpec.from_json(ema_raw),
        )


@dataclass(frozen=True, slots=True)
class TrainingState:
    run_id: str
    plan: TrainingPlan
    cursor: Cursor
    step: int
    weight_seen: float
    parameters: tuple[float, ...]
    velocity: tuple[float, ...]
    ema: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        name(self.run_id, "run identity")
        integer(self.step, "optimizer step")
        if number(self.weight_seen, "consumed weight") < 0:
            raise Invalid("consumed weight is negative")
        if self.cursor.epoch > self.plan.epochs or self.cursor.epoch == self.plan.epochs and self.cursor.ordinal:
            raise Invalid("state cursor is beyond the last epoch")
        if len(self.parameters) != self.plan.model.parameter_count or len(self.velocity) != len(self.parameters):
            raise Invalid("state vectors do not match model layout")
        if not all(isfinite(value) for value in self.parameters + self.velocity):
            raise Invalid("state vectors contain a nonfinite value")
        if self.ema is not None:
            if self.plan.ema is None:
                raise Invalid("EMA vector requires EMA to be enabled by the training plan")
            if len(self.ema) != len(self.parameters) or not all(isfinite(value) for value in self.ema):
                raise Invalid("EMA vector does not match the model layout or contains a nonfinite value")
        elif self.plan.ema is not None:
            raise Invalid("an EMA-enabled plan requires an EMA vector")

    @classmethod
    def initial(cls, run_id: str, plan: TrainingPlan) -> "TrainingState":
        parameters = plan.model.initial_parameters(plan.seed)
        # The EMA view starts from the training genesis parameters.
        return cls(
            run_id, plan, Cursor(), 0, 0.0, parameters, (0.0,) * len(parameters),
            parameters if plan.ema is not None else None,
        )

    @property
    def fingerprint(self) -> str:
        return object_digest(self.to_v1())

    def to_v1(self) -> dict[str, Any]:
        layout = self.plan.model.layout
        document = {
            "version": 1, "run_id": self.run_id, "plan": self.plan.to_json(),
            "layout": layout.to_json(), "cursor": self.cursor.to_json(), "committed_step": self.step,
            "weight_seen": self.weight_seen, "parameters": layout.named(self.parameters),
            "velocity": layout.named(self.velocity),
        }
        # Omit the view entirely when disabled so legacy v1 states stay byte-identical.
        if self.ema is not None:
            document["ema"] = layout.named(self.ema)
        return document

    @classmethod
    def from_v1(cls, value: Any) -> "TrainingState":
        raw = fields(
            value, ("version", "run_id", "plan", "layout", "cursor", "committed_step", "weight_seen",
                    "parameters", "velocity"), "training state", ("ema",),
        )
        integer(raw["version"], "state version", 1, 1)
        plan = TrainingPlan.from_json(raw["plan"])
        layout = plan.model.layout
        if layout.to_json() != raw["layout"]:
            raise Invalid("state layout does not match the declared model")
        ema_raw = raw.get("ema")
        return cls(
            raw["run_id"], plan, Cursor.from_json(raw["cursor"]), raw["committed_step"],
            number(raw["weight_seen"], "consumed weight"),
            layout.read_named(raw["parameters"], "parameters"), layout.read_named(raw["velocity"], "velocity"),
            None if ema_raw is None else layout.read_named(ema_raw, "ema"),
        )


class Optimizer:
    @staticmethod
    def apply(state: TrainingState, end: Cursor, weight: float, gradient: tuple[float, ...]) -> TrainingState:
        if end <= state.cursor or not isfinite(weight) or weight < 0:
            raise MeshError("invalid optimizer cursor or sample weight")
        if len(gradient) != len(state.parameters):
            raise MeshError("gradient does not match the optimizer layout")
        if weight == 0:
            if any(gradient):
                raise MeshError("zero weight may not have a nonzero gradient")
            # A skipped window changes neither optimizer state nor the EMA view.
            return TrainingState(
                state.run_id, state.plan, end, state.step, state.weight_seen,
                state.parameters, state.velocity, state.ema,
            )
        spec = state.plan.optimizer
        velocity = tuple(spec.momentum * prior + value for prior, value in zip(state.velocity, gradient, strict=True))
        parameters = tuple(prior - spec.rate * value for prior, value in zip(state.parameters, velocity, strict=True))
        ema = None if state.ema is None else state.plan.ema.advance(state.ema, parameters)
        return TrainingState(
            state.run_id, state.plan, end, state.step + 1, state.weight_seen + weight,
            parameters, velocity, ema,
        )
