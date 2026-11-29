"""The durable training contract and the optimizer's immutable current state."""

from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping

from ..codec import expect_digest, fields, integer, name, number, object_digest
from ..data import Cursor, Dataset
from ..errors import Invalid, MeshError
from .model import ModelSpec

MAX_SCHEDULE_TIERS = 32


@dataclass(frozen=True, slots=True)
class ScheduleTier:
    """One cumulative-weight band of the piecewise learning-rate schedule."""

    threshold: float
    rate: float

    def __post_init__(self) -> None:
        threshold = number(self.threshold, "schedule threshold")
        rate = number(self.rate, "learning rate")
        if threshold < 0 or rate < 0:
            raise Invalid("schedule thresholds and learning rates must be nonnegative")
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "rate", rate)

    def to_json(self) -> dict[str, float]:
        return {"threshold": float(self.threshold), "learning_rate": float(self.rate)}

    @classmethod
    def from_json(cls, value: Any) -> "ScheduleTier":
        tier = fields(value, ("threshold", "learning_rate"), "schedule tier")
        return cls(number(tier["threshold"], "schedule threshold"), number(tier["learning_rate"], "learning rate"))


@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    rate: float = 0.05
    momentum: float = 0.8
    # Empty keeps the v1 constant rate. Otherwise each tier applies once the cumulative
    # committed weight reaches its threshold; `rate` is the rate below the first tier.
    schedule: tuple[ScheduleTier, ...] = ()

    def __post_init__(self) -> None:
        if number(self.rate, "learning rate") < 0 or not 0 <= number(self.momentum, "momentum") < 1:
            raise Invalid("learning rate must be nonnegative and momentum is in [0,1)")
        object.__setattr__(self, "rate", number(self.rate, "learning rate"))
        object.__setattr__(self, "momentum", number(self.momentum, "momentum"))
        tiers: list[ScheduleTier] = []
        raw_schedule = self.schedule
        if raw_schedule is None or isinstance(raw_schedule, (str, bytes)):
            raise Invalid("optimizer schedule must be a sequence of threshold/rate pairs")
        for tier in raw_schedule:
            if isinstance(tier, ScheduleTier):
                tiers.append(tier)
            elif isinstance(tier, Mapping) and set(tier) == {"threshold", "learning_rate"}:
                tiers.append(ScheduleTier(tier["threshold"], tier["learning_rate"]))
            elif isinstance(tier, (tuple, list)) and len(tier) == 2:
                tiers.append(ScheduleTier(tier[0], tier[1]))
            else:
                raise Invalid("schedule tiers must be threshold/rate pairs")
        if len(tiers) > MAX_SCHEDULE_TIERS:
            raise Invalid("optimizer schedule has too many tiers")
        previous = -1.0
        for tier in tiers:
            if tier.threshold <= previous:
                raise Invalid("schedule thresholds must be strictly increasing")
            previous = tier.threshold
        object.__setattr__(self, "schedule", tuple(tiers))

    def rates(self) -> tuple[float, ...]:
        return (self.rate,) + tuple(tier.rate for tier in self.schedule)

    def rate_for(self, weight_before: float) -> float:
        """Select the rate from committed cumulative weight, excluding the current window."""
        if number(weight_before, "committed weight") < 0:
            raise Invalid("committed weight is negative")
        selected = self.rate
        for tier in self.schedule:
            if weight_before < tier.threshold:
                break
            selected = tier.rate
        return selected

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"learning_rate": float(self.rate), "momentum": float(self.momentum)}
        if self.schedule:
            payload["schedule"] = [tier.to_json() for tier in self.schedule]
        return payload

    @classmethod
    def from_json(cls, value: Any) -> "OptimizerSpec":
        optimizer = fields(
            value, ("learning_rate", "momentum"), "optimizer", ("schedule",),
        )
        tiers = optimizer.get("schedule")
        if tiers is None:
            schedule: tuple[ScheduleTier, ...] = ()
        else:
            if not isinstance(tiers, list):
                raise Invalid("optimizer schedule must be an array")
            schedule = tuple(ScheduleTier.from_json(item) for item in tiers)
        return cls(
            number(optimizer["learning_rate"], "learning rate"),
            number(optimizer["momentum"], "momentum"), schedule,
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

    def __post_init__(self) -> None:
        expect_digest(self.dataset, "training dataset")
        integer(self.seed, "training seed")
        integer(self.epochs, "epochs", 1, 1_000_000)
        integer(self.window_size, "window size", 1, 8192)
        integer(self.microbatch_size, "microbatch size", 1, self.window_size)

    def check_dataset(self, dataset: Dataset) -> None:
        if dataset.identity.fingerprint != self.dataset or self.model.width != dataset.identity.width:
            raise Invalid("dataset identity or model width does not match this training plan")

    def to_json(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset, "model": self.model.to_json(), "optimizer": self.optimizer.to_json(),
            "seed": self.seed, "epochs": self.epochs, "window_size": self.window_size,
            "microbatch_size": self.microbatch_size,
        }

    @classmethod
    def from_json(cls, value: Any) -> "TrainingPlan":
        raw = fields(value, ("dataset", "model", "optimizer", "seed", "epochs", "window_size", "microbatch_size"), "training plan")
        return cls(
            raw["dataset"], ModelSpec.from_json(raw["model"]), OptimizerSpec.from_json(raw["optimizer"]),
            raw["seed"], raw["epochs"], raw["window_size"], raw["microbatch_size"],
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

    @classmethod
    def initial(cls, run_id: str, plan: TrainingPlan) -> "TrainingState":
        parameters = plan.model.initial_parameters(plan.seed)
        return cls(run_id, plan, Cursor(), 0, 0.0, parameters, (0.0,) * len(parameters))

    @property
    def fingerprint(self) -> str:
        return object_digest(self.to_v1())

    def to_v1(self) -> dict[str, Any]:
        layout = self.plan.model.layout
        return {
            "version": 1, "run_id": self.run_id, "plan": self.plan.to_json(),
            "layout": layout.to_json(), "cursor": self.cursor.to_json(), "committed_step": self.step,
            "weight_seen": self.weight_seen, "parameters": layout.named(self.parameters),
            "velocity": layout.named(self.velocity),
        }

    @classmethod
    def from_v1(cls, value: Any) -> "TrainingState":
        raw = fields(
            value, ("version", "run_id", "plan", "layout", "cursor", "committed_step", "weight_seen",
                    "parameters", "velocity"), "training state",
        )
        integer(raw["version"], "state version", 1, 1)
        plan = TrainingPlan.from_json(raw["plan"])
        layout = plan.model.layout
        if layout.to_json() != raw["layout"]:
            raise Invalid("state layout does not match the declared model")
        return cls(
            raw["run_id"], plan, Cursor.from_json(raw["cursor"]), raw["committed_step"],
            number(raw["weight_seen"], "consumed weight"),
            layout.read_named(raw["parameters"], "parameters"), layout.read_named(raw["velocity"], "velocity"),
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
            return TrainingState(
                state.run_id, state.plan, end, state.step, state.weight_seen, state.parameters, state.velocity,
            )
        spec = state.plan.optimizer
        rate = spec.rate_for(state.weight_seen)
        velocity = tuple(spec.momentum * prior + value for prior, value in zip(state.velocity, gradient, strict=True))
        parameters = tuple(prior - rate * value for prior, value in zip(state.parameters, velocity, strict=True))
        return TrainingState(
            state.run_id, state.plan, end, state.step + 1, state.weight_seen + weight, parameters, velocity,
        )
