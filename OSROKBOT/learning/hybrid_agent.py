"""Headless strategy policies, bounded feedback, and tabular Q-learning."""

from collections import Counter, defaultdict
from enum import Enum
from math import log, ceil
from random import Random

from learning.failure_diagnostics import FailureDiagnostics
from learning.replay_memory import ReplayMemory, TrajectoryQuality, Transition
from learning.verified_rules import VerifiedRules
from schema.game_state import GameState, MarchStatus, ObservationStatus, ResourceType, TileType
from simulator.engine import TRAINING_BATCH, TRAINING_COST, UPGRADE_COST, FailureKind, SimAction, SimActionType
from simulator.event_budget import BudgetLesson, choose_budget_action


class Policy(str, Enum):
    RANDOM = "random"
    HEURISTIC = "heuristic"
    RL = "ablated_rl"
    HYBRID = "hybrid"


def candidate_actions(state: GameState) -> dict[str, SimAction]:
    actions = {
        "wait": SimAction(SimActionType.NOOP),
        "upgrade": SimAction(SimActionType.UPGRADE_BUILDING),
        "train": SimAction(SimActionType.TRAIN_TROOPS),
    }
    march = next((march for march in state.marches if march.status == MarchStatus.IDLE), None)
    if march is None:
        return actions
    busy_targets = {
        (m.target_x, m.target_y) for m in state.marches
        if m.status in (MarchStatus.MOVING_TO_TARGET, MarchStatus.GATHERING, MarchStatus.BATTLING)
    }
    for key, tile_type in (
        ("gather_food", TileType.RESOURCE_FOOD),
        ("gather_wood", TileType.RESOURCE_WOOD),
        ("attack", TileType.BARBARIAN_CAMP),
    ):
        target = min(
            (
                tile for tile in state.tiles.values() if tile.tile_type == tile_type
                and (tile.x, tile.y) not in busy_targets
                and (tile_type == TileType.BARBARIAN_CAMP or tile.remaining_resources)
            ),
            key=lambda tile: (tile.danger_level, tile.x**2 + tile.y**2, tile.x, tile.y),
            default=None,
        )
        if target is not None:
            kind = SimActionType.DISPATCH_ATTACK_MARCH if key == "attack" else SimActionType.DISPATCH_GATHER_MARCH
            actions[key] = SimAction(kind, march_id=march.march_id, target_x=target.x, target_y=target.y)
    return actions


def bounded_penalty(status: ObservationStatus, repeat_count: int) -> float:
    if status != ObservationStatus.VERIFIED:
        return 0.0
    base, cap, growth = 0.20, 2.0, 1.25
    max_exponent = ceil(log(cap / base, growth))
    return min(cap, base * growth ** min(max(0, repeat_count), max_exponent))


class StrategyPolicy:
    def __init__(self, policy: Policy, seed: int, *, game: str, version: str) -> None:
        self.policy = policy
        self.rng = Random(seed)
        self.rules = VerifiedRules()
        self.scope = {"game": game, "version": version}
        self.diagnostics = FailureDiagnostics(self.rules, **self.scope)
        self.replay = ReplayMemory()
        self.q: dict[tuple, dict[str, float]] = defaultdict(dict)
        self.failure_counts: Counter = Counter()
        self.training_episodes = 0
        self.budget_lessons: list[BudgetLesson] = []

    def budget_action(self, scenario, *, memory=True):
        return choose_budget_action(scenario, self.budget_lessons if memory else ())

    def observe_budget(self, scenario, outcome):
        lesson = BudgetLesson.verify(scenario, outcome)
        if lesson is not None and lesson not in self.budget_lessons:
            self.budget_lessons.append(lesson)
        return lesson

    @property
    def learns(self) -> bool:
        return self.policy in (Policy.RL, Policy.HYBRID)

    def options(self, state: GameState, remaining: tuple[int, int, int, int]) -> dict[str, SimAction]:
        available = {
            name: action for name, action in candidate_actions(state).items()
            if self.rules.rejection_reason(
                state, action, **self.scope, use_learned_rules=self.policy == Policy.HYBRID,
            ) is None
        }
        if self.policy != Policy.HYBRID:
            return available

        upgrades, recruits, supplies, camps = remaining
        minimum = self.rules.minimum_city_level(SimActionType.TRAIN_TROOPS, **self.scope)
        prerequisite_upgrades = max(0, minimum - state.city_level) if (
            recruits and minimum is not None and state.city_level is not None
        ) else 0
        planned_upgrades = max(upgrades, prerequisite_upgrades)
        training_batches = (recruits + TRAINING_BATCH - 1) // TRAINING_BATCH
        food_cost = planned_upgrades * UPGRADE_COST + training_batches * TRAINING_COST
        wood_cost = planned_upgrades * UPGRADE_COST
        food = state.get_effective_liquid_resource(ResourceType.FOOD)
        wood = state.get_effective_liquid_resource(ResourceType.WOOD)
        food_needed = food is None or food < food_cost
        wood_needed = wood is None or wood < wood_cost
        relevant = {
            "wait": True,
            "upgrade": bool(planned_upgrades or (recruits and minimum is None)),
            "train": bool(recruits and not prerequisite_upgrades and not (upgrades and food_needed)),
            "gather_food": food_needed and bool(food_cost),
            "gather_wood": bool(supplies) or (wood_needed and bool(wood_cost)),
            "attack": bool(camps) or (food_needed and bool(food_cost)),
        }
        return {name: action for name, action in available.items() if relevant[name]}

    @staticmethod
    def state_key(state: GameState, remaining: tuple[int, ...], options: dict, ticks_left: int) -> tuple:
        return (
            tuple(bool(goal) for goal in remaining),
            min(state.city_level, 5) if state.city_level is not None else None,
            tuple(options),
            min(state.active_marches_count or 0, 3),
            ticks_left <= 4,
        )

    def choose(self, options: dict[str, SimAction], state_key: tuple, *, training: bool) -> str:
        needed, _, _, active, _ = state_key
        build, recruit, gather, clear = needed
        priority = [
            *(["upgrade"] if build else []),
            *(["train"] if recruit else []),
            *(["gather_wood"] if gather else []),
            *(["attack"] if clear else []),
            *(["upgrade"] if recruit else []),
            *(["gather_food", "gather_wood"] if (build or recruit) and active < 2 else []),
            "wait",
        ]
        if self.policy == Policy.RANDOM:
            return self.rng.choice(tuple(options))
        if self.policy == Policy.HEURISTIC:
            return next(name for name in priority if name in options)
        exploration = max(0.08, 0.55 / (1 + self.training_episodes / 30))
        if training and self.rng.random() < exploration:
            return self.rng.choice(tuple(options))
        values = self.q.get(state_key, {})
        return max(options, key=lambda name: (values.get(name, 0.0), -priority.index(name) if name in priority else -len(priority)))

    def feedback(
        self, before: GameState, action: SimAction, outcome: dict, *, event_id: str,
        progress_delta: float, achieved: bool, training: bool,
    ) -> float:
        reward = 3.0 * progress_delta + (2.0 if achieved else 0.0)
        if action.action_type == SimActionType.NOOP:
            reward -= 0.025
        if action.action_type in (SimActionType.UPGRADE_BUILDING, SimActionType.TRAIN_TROOPS) and outcome.get("success"):
            reward -= 0.04

        status = before.global_status
        if self.policy == Policy.HYBRID and training:
            self.diagnostics.observe(before, action, outcome, event_id=event_id)
        if FailureKind.ACTION in outcome.get("failures", ()):
            signature = (action.action_type, outcome.get("failure_reason"), before.city_level)
            count = self.failure_counts[signature]
            reward -= bounded_penalty(status, count)
            if self.policy == Policy.HYBRID and training and status == ObservationStatus.VERIFIED:
                self.failure_counts[signature] += 1
        if FailureKind.LOST_BATTLE in outcome.get("failures", ()):
            reward -= bounded_penalty(status, 0)
        return reward

    def _update(self, transition: Transition) -> None:
        values = self.q[transition.state]
        current = values.get(transition.action, 0.0)
        next_values = self.q.get(transition.next_state, {})
        future = max((next_values.get(name, 0.0) for name in transition.next_actions), default=0.0)
        values[transition.action] = current + 0.25 * (transition.reward + 0.9 * future - current)

    def finish_training(self, trajectory: list[Transition], quality: TrajectoryQuality) -> None:
        if not self.learns:
            return
        self.training_episodes += 1
        self.replay.admit(trajectory, quality)
        if quality == TrajectoryQuality.TRUSTED:
            for transition in reversed(trajectory):
                self._update(transition)
            for transition in self.replay.sample(self.rng, 32):
                self._update(transition)
