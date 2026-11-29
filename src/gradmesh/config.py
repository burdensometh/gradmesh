"""User-facing settings separate stable training semantics from execution topology."""

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any

from .codec import fields, integer, limited_read, number
from .data import Dataset
from .errors import Invalid
from .trainer.model import LossSpec, ModelSpec
from .trainer.state import OptimizerSpec, TrainingPlan


@dataclass(frozen=True, slots=True)
class Execution:
    workers: int = 3
    min_workers: int = 2
    max_attempts: int = 4
    bucket_size: int = 16
    timeout_ms: int = 5000
    heartbeat_ms: int = 250
    reuse_workers: bool = False

    def __post_init__(self) -> None:
        integer(self.workers, "workers", 2, 64)
        integer(self.min_workers, "minimum workers", 2, self.workers)
        integer(self.max_attempts, "maximum attempts", 1, 16)
        integer(self.bucket_size, "bucket size", 1, 65_536)
        integer(self.timeout_ms, "attempt timeout", 50, 600_000)
        integer(self.heartbeat_ms, "heartbeat", 10, self.timeout_ms)
        if type(self.reuse_workers) is not bool:
            raise Invalid("reuse_workers must be true or false")

    @classmethod
    def from_config(cls, value: Any) -> "Execution":
        data = fields(
            value, (), "execution",
            ("workers", "min_workers", "max_attempts", "bucket_size", "timeout_ms", "heartbeat_ms", "reuse_workers"),
        )
        return cls(**data)


@dataclass(frozen=True, slots=True)
class Config:
    kind: str = "linear"
    hidden: int = 0
    seed: int = 7
    epochs: int = 2
    window_size: int = 8
    microbatch_size: int = 3
    optimizer: OptimizerSpec = OptimizerSpec()
    execution: Execution = Execution()
    loss: LossSpec = LossSpec()

    def plan(self, data: Dataset) -> TrainingPlan:
        return TrainingPlan(
            data.identity.fingerprint, ModelSpec(self.kind, data.identity.width, self.hidden), self.optimizer,
            self.seed, self.epochs, self.window_size, self.microbatch_size, self.loss,
        )

    @classmethod
    def load(cls, path: Path) -> "Config":
        try:
            raw = tomllib.loads(limited_read(path, 65_536).decode("utf-8"))
        except (UnicodeError, tomllib.TOMLDecodeError) as exc:
            raise Invalid(f"invalid TOML config: {exc}") from exc
        config = fields(raw, (), "configuration", ("training", "optimizer", "execution", "loss"))
        training = fields(
            config.get("training", {}), (), "training",
            ("kind", "hidden", "seed", "epochs", "window_size", "microbatch_size"),
        )
        optimizer = fields(config.get("optimizer", {}), (), "optimizer", ("learning_rate", "momentum"))
        defaults = OptimizerSpec()
        policy = OptimizerSpec(
            number(optimizer.get("learning_rate", defaults.rate), "learning rate"),
            number(optimizer.get("momentum", defaults.momentum), "momentum"),
        )
        loss = cls._load_loss(config.get("loss", {}))
        execution = Execution.from_config(config.get("execution", {}))
        return cls(**training, optimizer=policy, execution=execution, loss=loss)

    @staticmethod
    def _load_loss(section: dict[str, Any]) -> LossSpec:
        raw = fields(section, (), "loss", ("kind", "threshold"))
        kind = raw.get("kind", "squared")
        if kind == "squared":
            if "threshold" in raw:
                raise Invalid("the squared loss does not take a threshold")
            return LossSpec()
        if kind == "huber":
            if "threshold" not in raw:
                raise Invalid("the Huber loss requires a positive threshold")
            return LossSpec("huber", number(raw["threshold"], "Huber threshold"))
        raise Invalid("loss kind must be squared or huber")
