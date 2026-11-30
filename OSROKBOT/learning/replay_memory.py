"""Bounded, quality-gated replay with protected milestone experiences."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from random import Random


class TrajectoryQuality(str, Enum):
    TRUSTED = "TRUSTED"
    UNCERTAIN = "UNCERTAIN"
    INVALID = "INVALID"


@dataclass(frozen=True)
class Transition:
    state: tuple
    action: str
    reward: float
    next_state: tuple
    next_actions: tuple[str, ...]
    milestone: bool = False


class ReplayMemory:
    def __init__(self, capacity: int = 2_000) -> None:
        if capacity < 5:
            raise ValueError("Replay capacity must be at least five.")
        protected = capacity // 5
        self.milestones: deque[Transition] = deque(maxlen=protected)
        self.recent: deque[Transition] = deque(maxlen=capacity - protected)
        self.quarantine: deque[tuple[TrajectoryQuality, tuple[Transition, ...]]] = deque(maxlen=20)

    def admit(self, transitions: list[Transition], quality: TrajectoryQuality) -> None:
        if quality != TrajectoryQuality.TRUSTED:
            self.quarantine.append((quality, tuple(transitions[-100:])))
            return
        for transition in transitions:
            destination = self.milestones if transition.milestone else self.recent
            destination.append(transition)

    def sample(self, rng: Random, count: int) -> list[Transition]:
        milestone_count = min(len(self.milestones), (count + 4) // 5)
        recent_count = min(len(self.recent), count - milestone_count)
        milestone_count = min(len(self.milestones), count - recent_count)
        return rng.sample(list(self.milestones), milestone_count) + rng.sample(list(self.recent), recent_count)
