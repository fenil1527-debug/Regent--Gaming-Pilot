"""Versioned, data-only strategy checkpoints shared by headless sessions."""

from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from learning.hybrid_agent import Policy, StrategyPolicy
from learning.replay_memory import ReplayMemory, TrajectoryQuality, Transition
from learning.verified_rules import Prerequisite
from simulator.engine import SimActionType
from simulator.event_budget import Budget, BudgetLesson, Outcome


def atomic_json(path: Path, value: dict) -> None:
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(value, f, allow_nan=False, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def as_tuple(value):
    return tuple(as_tuple(item) for item in value) if isinstance(value, list) else value


def transition(row: dict) -> Transition:
    return Transition(as_tuple(row["state"]), row["action"], row["reward"], as_tuple(row["next_state"]),
                      tuple(row["next_actions"]), row["milestone"])


def save_checkpoint(path: Path, agent: StrategyPolicy, progress: dict) -> None:
    replay = agent.replay
    atomic_json(path, {
        "format": 1, "policy": agent.policy.value, "scope": agent.scope, "progress": progress,
        "rng": agent.rng.getstate(), "episodes": agent.training_episodes,
        "q": list(agent.q.items()), "failures": list(agent.failure_counts.items()),
        "rules": [[asdict(rule), sorted(e.supporting_events), e.contradicted]
                  for rule, e in agent.rules.evidence_items()],
        "replay": {"capacity": replay.recent.maxlen + replay.milestones.maxlen,
                   "recent": [asdict(t) for t in replay.recent],
                   "milestones": [asdict(t) for t in replay.milestones],
                   "quarantine": [[q.value, [asdict(t) for t in ts]] for q, ts in replay.quarantine]},
        "budget_lessons": [asdict(lesson) for lesson in agent.budget_lessons],
    })


def load_checkpoint(path: Path, *, policy=Policy.HYBRID, game: str, version: str) -> tuple[StrategyPolicy, dict]:
    row = json.loads(path.read_text(encoding="utf-8"))
    if row["format"] != 1 or row["policy"] != policy.value or row["scope"] != {"game": game, "version": version}:
        raise ValueError("Checkpoint format, game, version or policy differs from this session.")
    agent = StrategyPolicy(policy, 0, game=game, version=version)
    agent.rng.setstate(as_tuple(row["rng"]))
    agent.training_episodes = row["episodes"]
    agent.q.update((as_tuple(key), values) for key, values in row["q"])
    for (action, reason, level), count in row["failures"]:
        agent.failure_counts[(SimActionType(action), reason, level)] = count
    for data, events, contradicted in row["rules"]:
        rule = Prerequisite(**dict(data, action=SimActionType(data["action"])))
        agent.rules.restore_evidence(rule, events, contradicted)
    replay = row["replay"]
    agent.replay = ReplayMemory(replay["capacity"])
    agent.replay.recent.extend(transition(t) for t in replay["recent"])
    agent.replay.milestones.extend(transition(t) for t in replay["milestones"])
    agent.replay.quarantine.extend((TrajectoryQuality(q), tuple(transition(t) for t in ts))
                                   for q, ts in replay["quarantine"])
    for record in row["budget_lessons"]:
        lesson = BudgetLesson.verify(Budget(**record["scenario"]), Outcome(**record["actual"]))
        if lesson is None or lesson.alternative != Outcome(**record["alternative"]):
            raise ValueError("The saved opportunity-cost evidence could not be reproduced.")
        agent.budget_lessons.append(lesson)
    return agent, row["progress"]
