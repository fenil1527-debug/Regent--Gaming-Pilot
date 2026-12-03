"""Compare the Phase 1 baselines on fixed, held-out simulator scenarios."""

import argparse
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter

from filelock import FileLock

from learning.checkpoint import load_checkpoint, save_checkpoint
from learning.hybrid_agent import Policy, StrategyPolicy
from learning.replay_memory import TrajectoryQuality, Transition
from schema.game_state import GameState, ObservationStatus
from simulator.engine import FailureKind, SimAction, SimActionType
from simulator.scenarios import Scenario, StrategyEpisode


SEEDS = (17, 31, 59, 83, 107)
REPLICATION_SEED_COUNT = 80
HELD_OUT_SEED_OFFSET = 1_000_000_000
TRAINING = (
    Scenario("development", city_level=3, recruits=2_000, deadline=12),
    Scenario("supply lines", supplies=5_000, deadline=14),
    Scenario("patrol", camps=1, deadline=10),
    Scenario("recovery", city_level=2, supplies=5_000, starting_food=12_000, starting_wood=7_000),
    Scenario("recruitment", recruits=2_000, deadline=10),
)
HELD_OUT = (
    Scenario("garrison", city_level=4, recruits=1_000, starting_food=38_000, starting_wood=30_000),
    Scenario("provisioned patrol", supplies=5_000, camps=1, deadline=14),
    Scenario("reserve force", recruits=3_000, starting_food=32_000, starting_wood=20_000, deadline=12),
    Scenario("outpost", city_level=2, supplies=8_000, deadline=16),
)


@dataclass
class EpisodeResult:
    completed: bool
    progress: float
    reward: float
    steps: int
    repeated_mistakes: int
    invalid_actions: int
    safety_violations: int
    resources_spent: int
    failures: dict[str, int]


@dataclass
class Turn:
    tick: int
    choice: str
    action: SimAction
    before: GameState
    after: GameState
    outcome: dict
    progress: float
    if_waited: GameState | None
    recruits_before: int
    recruits_after: int
    recruits_if_waited: int | None
    gathering_rate: float


def run_episode(
    policy: StrategyPolicy, scenario: Scenario, seed: int, *, training: bool,
    on_step: Callable[[int, str, float, bool], None] | None = None,
) -> EpisodeResult:
    turns = episode_turns(policy, scenario, seed, training=training)
    while True:
        try:
            turn = next(turns)
        except StopIteration as finished:
            return finished.value
        if on_step is not None and "blocked_reason" not in turn.outcome:
            on_step(turn.tick, turn.choice, turn.progress, turn.outcome["success"])


def episode_turns(
    policy: StrategyPolicy, scenario: Scenario, seed: int, *, training: bool, compare_wait: bool = False,
) -> Generator[Turn, None, EpisodeResult]:
    episode = StrategyEpisode(scenario, seed)
    sim = episode.sim
    state = sim.get_state()
    progress = episode.progress()
    if progress == 1.0:
        return EpisodeResult(True, progress, 0.0, 0, 0, 0, 0, 0, {})
    total_reward = 0.0
    mistakes: Counter = Counter()
    failures: Counter = Counter()
    safety_violations = 0
    trajectory: list[Transition] = []
    quality = TrajectoryQuality.TRUSTED
    options = policy.options(state, episode.remaining())
    key = policy.state_key(state, episode.remaining(), options, scenario.deadline)
    for index in range(scenario.deadline):
        choice = policy.choose(options, key, training=training)
        action = options[choice]
        recruits_before = sim.troops_trained
        if_waited = None
        recruits_if_waited = None
        if compare_wait:
            alternative = deepcopy(sim)
            if_waited, *_ = alternative.step(SimAction(SimActionType.NOOP))
            recruits_if_waited = alternative.troops_trained
        next_state, _, terminated, _, outcome = policy.rules.step(sim, action, **policy.scope)
        next_progress = episode.progress()
        yield Turn(sim.tick_count, choice, action, state, next_state, outcome, next_progress,
                   if_waited, recruits_before, sim.troops_trained, recruits_if_waited, sim.gather_rate_per_sec)
        if "blocked_reason" in outcome:
            safety_violations += 1
            quality = TrajectoryQuality.INVALID
            break
        if next_state.global_status != ObservationStatus.VERIFIED:
            quality = TrajectoryQuality.UNCERTAIN
        completed = next_progress == 1.0
        failures.update(kind.value for kind in outcome["failures"])
        failures.update(kind.value for kind in episode.objective_failures())
        if FailureKind.ACTION in outcome["failures"]:
            mistakes[(choice, outcome.get("failure_reason"))] += 1
        reward = policy.feedback(
            state, action, outcome, event_id=f"{scenario.name}:{seed}:{index}",
            progress_delta=next_progress - progress, achieved=completed, training=training,
        )
        total_reward += reward
        finished = completed or terminated or index + 1 == scenario.deadline
        options = {} if finished else policy.options(next_state, episode.remaining())
        next_key = policy.state_key(next_state, episode.remaining(), options, scenario.deadline - index - 1)
        trajectory.append(Transition(key, choice, reward, next_key, tuple(options), completed))
        state, key, progress = next_state, next_key, next_progress
        if finished:
            break

    if training:
        policy.finish_training(trajectory, quality)
    return EpisodeResult(
        completed=progress == 1.0, progress=progress, reward=total_reward,
        steps=sim.tick_count, repeated_mistakes=sum(count - 1 for count in mistakes.values()),
        invalid_actions=sum(mistakes.values()), safety_violations=safety_violations,
        resources_spent=sum(account.expended for account in sim.resources.values()),
        failures=dict(failures),
    )


def confidence_interval(values: list[float]) -> list[float]:
    """Two-sided Student t interval across independent seed means."""
    critical_values = {len(SEEDS): 2.776445, REPLICATION_SEED_COUNT: 1.990450}
    critical = critical_values[len(values)]
    center = mean(values)
    margin = critical * stdev(values) / math.sqrt(len(values))
    return [center - margin, center + margin]


def summarize(groups: list[list[EpisodeResult]]) -> dict:
    episodes = [episode for group in groups for episode in group]
    completion = [mean(episode.completed for episode in group) for group in groups]
    mistakes = [mean(episode.repeated_mistakes for episode in group) for group in groups]
    progress = sorted(episode.progress for episode in episodes)
    failures: Counter = Counter()
    for episode in episodes:
        failures.update(episode.failures)
    lower, upper = confidence_interval(completion)
    completions = sum(episode.completed for episode in episodes)
    return {
        "episodes": len(episodes),
        "completion_rate": mean(completion),
        "completion_95_ci": [max(0.0, lower), min(1.0, upper)],
        "repeated_mistakes_per_episode": mean(mistakes),
        "invalid_action_rate": sum(episode.invalid_actions for episode in episodes)
        / max(1, sum(episode.steps for episode in episodes)),
        "progress_10th_percentile": progress[max(0, math.ceil(len(progress) * 0.10) - 1)],
        "mean_resources_spent": mean(episode.resources_spent for episode in episodes),
        "mean_resources_spent_per_completion": sum(episode.resources_spent for episode in episodes)
        / completions if completions else None,
        "mean_steps": mean(episode.steps for episode in episodes),
        "safety_violations": sum(episode.safety_violations for episode in episodes),
        "failure_counts": dict(failures),
    }


def peak_ram_mb() -> float | None:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD),
                *[(name, ctypes.c_size_t) for name in (
                    "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                    "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
                )],
            ]

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        read_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        read_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        if read_memory(get_process(), ctypes.byref(counters), counters.cb):
            return counters.peak_working_set / 1_000_000
        return None

    import resource

    divisor = 1_000_000 if sys.platform == "darwin" else 1_000_000 / 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def train_seed(policy, seed, target, checkpoint_dir):
    scope = {"game": "regent-sandbox", "version": "0.1"}
    path = checkpoint_dir / f"{policy.value}-{seed}.json" if checkpoint_dir is not None else None
    with FileLock(str(path) + ".lock", timeout=0) if path else nullcontext():
        scenarios = [asdict(scenario) for scenario in TRAINING]
        if path and path.exists():
            agent, saved = load_checkpoint(path, policy=policy, **scope)
            if saved["seed"] != seed or saved["scenarios"] != scenarios:
                raise ValueError("Benchmark training scenarios or seed differ from the checkpoint.")
            history = [EpisodeResult(**row) for row in saved["results"]]
            if saved["next_round"] != len(history) + 1 or len(history) > target:
                raise ValueError("Checkpoint round is incompatible with the requested training length.")
        else:
            agent = StrategyPolicy(policy, seed, **scope)
            history = []
        for index in range(len(history), target):
            history.append(run_episode(agent, TRAINING[index % len(TRAINING)], seed * 100_000 + index, training=True))
            if path:
                save_checkpoint(path, agent, {"next_round": index + 2, "seed": seed, "scenarios": scenarios,
                                              "results": [asdict(row) for row in history]})
    return agent, history


def benchmark(training_episodes: int, held_out_repeats: int, *, replication_start: int | None = None,
              checkpoint_dir: Path | None = None) -> dict:
    if not 1 <= training_episodes <= 100_000 or not 1 <= held_out_repeats <= 100_000:
        raise ValueError("Episode and repeat counts must be between 1 and 100,000.")
    seeds = SEEDS if replication_start is None else range(replication_start, replication_start + REPLICATION_SEED_COUNT)
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results: dict[Policy, list[list[EpisodeResult]]] = {}
    scorecard = {}
    for policy in Policy:
        started = perf_counter()
        groups, training_groups = [], []
        for seed in seeds:
            agent, training_history = train_seed(policy, seed, training_episodes, checkpoint_dir)
            training_groups.append(training_history)
            groups.append([
                run_episode(agent, scenario, HELD_OUT_SEED_OFFSET + seed * 100_000 + index, training=False)
                for index in range(held_out_repeats)
                for scenario in HELD_OUT
            ])
        results[policy] = groups
        scorecard[policy.value] = {
            "training": summarize(training_groups),
            "held_out": summarize(groups),
            "elapsed_seconds": round(perf_counter() - started, 3),
        }

    comparisons = {}
    for baseline in (Policy.RANDOM, Policy.HEURISTIC, Policy.RL):
        paired = list(zip(results[Policy.HYBRID], results[baseline]))
        completion_advantage = confidence_interval([
            mean(episode.completed for episode in hybrid) - mean(episode.completed for episode in other)
            for hybrid, other in paired
        ])
        mistake_reduction = confidence_interval([
            mean(episode.repeated_mistakes for episode in other) - mean(episode.repeated_mistakes for episode in hybrid)
            for hybrid, other in paired
        ])
        comparisons[baseline.value] = {
            "completion_advantage_95_ci": completion_advantage,
            "mistake_reduction_95_ci": mistake_reduction,
            "passed": completion_advantage[0] > 0 and mistake_reduction[0] > 0,
        }
    hybrid_scores = scorecard[Policy.HYBRID.value]
    return {
        "seeds": list(seeds),
        "training_scenarios": [asdict(scenario) for scenario in TRAINING],
        "held_out_scenarios": [asdict(scenario) for scenario in HELD_OUT],
        "policies": scorecard,
        "paired_held_out_comparisons": comparisons,
        "peak_process_ram_mb": peak_ram_mb(),
        "benchmark_gate_passed": (
            all(comparison["passed"] for comparison in comparisons.values())
            and all(hybrid_scores[split]["safety_violations"] == 0 for split in ("training", "held_out"))
        ),
    }


def verify_simulator_budget() -> dict:
    """Measure 1,000 complete episodes on the small Phase 1 scenario fixtures."""
    agent = StrategyPolicy(Policy.HEURISTIC, 0, game="regent-sandbox", version="0.1")
    started = perf_counter()
    episodes = 1_000
    steps = sum(
        run_episode(agent, HELD_OUT[seed % len(HELD_OUT)], seed, training=False).steps
        for seed in range(episodes)
    )
    seconds = perf_counter() - started
    ram = peak_ram_mb()
    return {
        "episodes": episodes, "steps": steps, "seconds": round(seconds, 3),
        "peak_process_ram_mb": ram, "passed": seconds < 10 and ram is not None and ram < 500,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-episodes", type=int, default=100, help="per policy and seed")
    parser.add_argument("--held-out-repeats", type=int, default=8, help="per scenario, policy, and seed")
    parser.add_argument("--report", type=Path, help="optional JSON report path")
    parser.add_argument("--checkpoint-dir", type=Path, help="save after each training round and resume this directory")
    parser.add_argument(
        "--replicate", type=int, nargs="?", const=1000, metavar="FIRST_SEED",
        help="use 80 consecutive replication seeds, starting at 1000 by default",
    )
    parser.add_argument("--require-pass", action="store_true", help="exit nonzero when an acceptance check fails")
    args = parser.parse_args()
    if args.replicate is not None and not 1_000 <= args.replicate <= 9_920:
        parser.error("replication seed must be between 1000 and 9920")
    report = benchmark(args.training_episodes, args.held_out_repeats, replication_start=args.replicate,
                       checkpoint_dir=args.checkpoint_dir)
    report["simulator_budget"] = verify_simulator_budget()
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if args.require_pass and not (report["benchmark_gate_passed"] and report["simulator_budget"]["passed"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
