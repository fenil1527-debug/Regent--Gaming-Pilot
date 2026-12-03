import importlib
import json
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Native(Settings):
    kind: Literal["native"]
    game: str = Field(min_length=1)
    reward: Literal["environment"]
    preprocessing: Literal["none", "atari"] = "none"


class Screen(Settings):
    kind: Literal["screen"]
    backend: str = Field(pattern=r"^[\w.]+:\w+$")
    actions: list[str] = Field(min_length=2)
    reward: Literal["transition"]
    window_title: str | None = Field(default=None, min_length=1)
    timeout_seconds: float = Field(default=8, gt=0, le=120)
    frozen_steps: int = Field(default=24, ge=2)

    @model_validator(mode="after")
    def action_names(self):
        if len(set(self.actions)) != len(self.actions) or any(not a.strip() for a in self.actions):
            raise ValueError("Each action must have a distinct, nonempty name.")
        return self


class GameConfig(Settings):
    adapter: Annotated[Union[Native, Screen], Field(discriminator="kind")]
    reference_policy: str = Field(pattern=r"^[\w.]+:\w+$")
    max_episode_steps: int = Field(gt=0)
    train_seed: int = Field(ge=0, lt=1_000_000)
    evaluation_seeds: list[int] = Field(min_length=2)
    rollout_steps: int = Field(default=256, ge=32)
    checkpoint_steps: int = Field(default=2048, gt=0)
    minimum_reference_advantage: float = Field(default=0.0, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def training_schedule(self):
        if len(set(self.evaluation_seeds)) != len(self.evaluation_seeds) or any(
                not 1_000_000 <= seed < 2**32 for seed in self.evaluation_seeds):
            raise ValueError("Evaluation seeds must be distinct and in [1000000, 2**32).")
        if self.checkpoint_steps % self.rollout_steps or self.rollout_steps % 32:
            raise ValueError("Checkpoint intervals must contain whole rollouts and rollouts whole batches of 32.")
        return self

    @classmethod
    def read(cls, path: Path):
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))


def resolve(name):
    module, function = name.split(":")
    value = getattr(importlib.import_module(module), function)
    if not callable(value):
        raise ValueError(f"Expected a callable at {name}")
    return value
