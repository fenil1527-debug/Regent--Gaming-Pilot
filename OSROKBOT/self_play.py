"""Learn command effects through play and use them to choose economic goals."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from math import log2
from random import Random
from statistics import mean
from typing import NamedTuple
from uuid import uuid4

from filelock import FileLock

from autoplay import SESSIONS
from evaluation.benchmark_runner import Turn
from learning.checkpoint import atomic_json
from learning.hybrid_agent import candidate_actions
from learning.verified_rules import VerifiedRules
from schema.game_state import ResourceType
from simulator.engine import SimAction, SimActionType
from simulator.scenarios import ScenarioGenerator


SCOPE = dict(game="regent-economy", version="2")
COMMANDS = ("wait", "gather_food", "gather_wood", "upgrade", "train")
MAX_GOAL_TICKS = 24
WAIT = SimAction(SimActionType.NOOP)
PRACTICE_ROUNDS = 480
MODEL = SESSIONS / "economic-effects-v2.json"


class Position(NamedTuple):
    food: float
    wood: float
    city: float
    recruits: float

    def value(self):
        # Liquid reserves matter most below 15,000. Development and recruits have diminishing returns.
        reserves = (min(self.food, 15_000) + min(self.wood, 15_000)) / 2_500
        return reserves + (self.food + self.wood) / 100_000 + 4 * log2(self.city) + 3 * log2(1 + self.recruits / 1_000)

    def plus(self, delta):
        return Position(*(x + y for x, y in zip(self, delta)))


def position(sim):
    return Position(sim.resources[ResourceType.FOOD].available, sim.resources[ResourceType.WOOD].available,
                    sim.city_level, sim.troops_trained)


def world(seed):
    rng = Random(seed)
    sim = ScenarioGenerator.make_resource_gathering_scenario(seed, grid_radius=2, rich_nodes_count=4)
    sim.city_level = rng.randint(1, 4)
    sim.training_min_city_level = 3
    sim.upgrade_duration = 2
    sim.troops_trained = 1000 * rng.randint(0, 2)
    sim.idle_reserve_troops += sim.troops_trained
    for resource in (ResourceType.FOOD, ResourceType.WOOD):
        sim.resources[resource].available = rng.randint(3_000, 38_000)
    sim.gather_rate_per_sec = 1000
    for march in sim.marches.values():
        march.load_capacity = 5000
    return sim


def available(sim):
    state = sim.get_state()
    rules = VerifiedRules()
    return {name: action for name, action in candidate_actions(state).items()
            if name in COMMANDS and rules.rejection_reason(state, action, **SCOPE) is None}


class Effects:
    def __init__(self, rows=None):
        self.rows = {} if rows is None else rows

    @staticmethod
    def key(city, name):
        return f"{min(int(city), 4)}/{name}"

    def observe(self, before, name, after, waited):
        row = self.rows.setdefault(self.key(before.city, name), {"count": 0, "sum": [0, 0, 0, 0]})
        row["count"] += 1
        row["sum"] = [total + actual - idle for total, actual, idle in zip(row["sum"], after, waited)]

    def predict(self, state, name):
        row = self.rows.get(self.key(state.city, name))
        if row:
            future = state.plus([value / row["count"] for value in row["sum"]])
            if min(future.food, future.wood) >= 0:
                return future
        return None


@dataclass
class Goal:
    command: str
    description: str
    metric: str | None
    target: float | None
    trials: int
    scores: dict
    follow_up: str | None


def choose(model, state, commands, rng):
    scores, follow_ups = {}, {}
    for name in commands:
        future = model.predict(state, name)
        if future is None:
            continue
        follow_ups[name] = None
        benefit = 0
        for second in COMMANDS:
            later = model.predict(future, second)
            if later is not None and later.value() - future.value() > benefit:
                follow_ups[name], benefit = second, later.value() - future.value()
        scores[name] = future.value() - state.value() + 0.8 * benefit
    if not scores:
        name = rng.choice(tuple(commands))
        return Goal(name, f"Explore {name.replace('_', ' ')}", None, None, 0, {}, None)
    # Prefer waiting over a known ineffective command when projected benefits are tied.
    name = max(scores, key=lambda item: (scores[item], item == "wait"))
    future = model.predict(state, name)
    metric = next((key for key in Position._fields if getattr(future, key) > getattr(state, key)), None)
    target = getattr(future, metric) if metric else None
    if metric in ("food", "wood"):
        description = f"Bring home {target - getattr(state, metric):,.0f} {metric}"
    elif metric == "city":
        description = f"Reach city level {target:,.0f}"
    elif metric == "recruits":
        description = f"Train {target - state.recruits:,.0f} troops"
    else:
        description = "Hold current reserves"
    return Goal(name, description, metric, target, model.rows[model.key(state.city, name)]["count"],
                {key: round(value, 3) for key, value in scores.items()}, follow_ups[name])


def play_goal(sim, goal, action, *, observe=None, compare_wait=False):
    """Issue one order and follow it through delivery or project completion."""
    before = position(sim)
    idle = deepcopy(sim)
    rules = VerifiedRules()
    for tick in range(MAX_GOAL_TICKS):
        state = sim.get_state()
        recruits = sim.troops_trained
        waited_state = waited_recruits = None
        if compare_wait:
            alternative = deepcopy(sim)
            waited_state, *_ = alternative.step(WAIT)
            waited_recruits = alternative.troops_trained
        command = action if tick == 0 else WAIT
        after, _, terminal, truncated, outcome = rules.step(sim, command, **SCOPE)
        idle.step(WAIT)
        waited = position(idle)
        current = position(sim)
        if goal.metric:
            start = getattr(before, goal.metric)
            achieved = getattr(current, goal.metric) - getattr(waited, goal.metric)
            progress = max(0, min(1, achieved / (goal.target - start)))
        else:
            progress = float(outcome["success"])
        finished = (terminal or truncated or not outcome["success"] or tick + 1 == MAX_GOAL_TICKS
                    or (not after.active_marches_count and not after.city_queue_remaining_sec))
        if finished and observe is not None:
            observe(before, goal.command, current, waited)
        yield Turn(sim.tick_count, goal.command if tick == 0 else "wait", command, state, after, outcome, progress,
                   waited_state, recruits, sim.troops_trained, waited_recruits, sim.gather_rate_per_sec)
        if finished:
            return


def practice(count=PRACTICE_ROUNDS):
    model, rng = Effects(), Random(154)
    for index in range(count):
        sim = world(-2 - index)
        commands = available(sim)
        name = rng.choice(tuple(commands))
        trial = Goal(name, "Practice", None, None, 0, {}, None)
        for _ in play_goal(sim, trial, commands[name], observe=model.observe):
            pass
    return model


def learned_model(path=MODEL, *, experience=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["scope"] != SCOPE:
                raise ValueError("Incompatible economic training checkpoint")
            model = Effects(saved["effects"])
        else:
            model = practice()
        if experience is not None:
            model.observe(*experience)
        if experience is not None or not path.exists():
            atomic_json(path, {"scope": SCOPE, "effects": model.rows})
        return model


class SelfPlay:
    def __init__(self, model, seed):
        self.model, self.sim, self.rng = model, world(seed), Random(seed)

    def select(self):
        commands = available(self.sim)
        goal = choose(self.model, position(self.sim), commands, self.rng)
        return goal, commands[goal.command]


def run(model, seed, goals, *, slot_ticks=None):
    game = SelfPlay(model, seed)
    initial = position(game.sim)
    decisions = []
    for _ in range(goals):
        start_tick = game.sim.tick_count
        before = position(game.sim)
        goal, action = game.select()
        for turn in play_goal(game.sim, goal, action):
            pass
        after = position(game.sim)
        decisions.append(dict(goal=asdict(goal), before=before._asdict(), after=after._asdict(),
                              tick=turn.tick, gain=round(after.value() - before.value(), 3)))
        if slot_ticks is not None:
            for _ in range(slot_ticks - (game.sim.tick_count - start_tick)):
                game.sim.step(WAIT)
    return {"seed": seed, "gain": position(game.sim).value() - initial.value(), "goals": decisions}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--goals", type=int, default=5)
    args = parser.parse_args(argv)
    if not 1 <= args.goals <= 100:
        parser.error("--goals must be between 1 and 100")
    model = learned_model()
    demo = run(model, args.seed, args.goals)
    pairs = []
    for seed in range(1_000_000, 1_000_032):
        pairs.append({"seed": seed, "trained": run(model, seed, args.goals, slot_ticks=MAX_GOAL_TICKS)["gain"],
                      "untrained": run(Effects(), seed, args.goals, slot_ticks=MAX_GOAL_TICKS)["gain"]})
    folder = SESSIONS / uuid4().hex
    folder.mkdir()
    report = dict(demo=demo, paired=pairs, mean_trained=mean(row["trained"] for row in pairs),
                  mean_untrained=mean(row["untrained"] for row in pairs))
    atomic_json(folder / "self-play.json", report)
    for row in demo["goals"]:
        print(f'{row["goal"]["description"]} | {row["goal"]["command"]} | actual gain {row["gain"]:+.2f}')
    print(f'Held-out mean gain over {len(pairs)} starts: trained {report["mean_trained"]:.2f}, '
          f'untrained {report["mean_untrained"]:.2f}')
    print(folder / "self-play.json")
