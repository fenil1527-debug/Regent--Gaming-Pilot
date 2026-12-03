"""Check restart and opportunity-cost transfer in the three-day budget simulator."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from uuid import uuid4

from learning.checkpoint import atomic_json, load_checkpoint, save_checkpoint
from learning.hybrid_agent import Policy, StrategyPolicy
from simulator.event_budget import Budget, play_round


SCOPE = {"game": "regent-event-budget", "version": "1"}
ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT.parent / ".regent-sessions"
TRAIN = Budget()


def learn(folder):
    folder.mkdir(parents=True, exist_ok=False)
    agent = StrategyPolicy(Policy.HYBRID, 17, **SCOPE)
    before = agent.budget_action(TRAIN)
    actual = play_round(TRAIN, before)
    lesson = agent.observe_budget(TRAIN, actual)
    if lesson is None:
        raise ValueError("No verified opportunity-cost lesson after the first round.")
    after = agent.budget_action(TRAIN)
    evidence = asdict(lesson)
    progress = {"next_round": 2, "before": before, "after": after, "evidence": evidence}
    atomic_json(folder / "training.json", {
        **progress, "reason": f"Buying left {actual.gold_at_entry} gold at entry. Entry cost {TRAIN.entry_cost}. "
                              f"Saving from the same start supplied {lesson.alternative.gold_at_entry} gold."
    })
    save_checkpoint(folder / "planner.json", agent, progress)
    print(f"The first decision ({before}) left {actual.gold_after_decision} gold and missed the event. "
          f"Saving entered it. The learned decision is {after}.", flush=True)


def held_out(seed, count):
    # Anchor both controls, a profitable reservation, and a better immediate upgrade.
    cases = [Budget(130, 40, 85, 2, 2), Budget(84, 30, 120, 4, 3),
             Budget(89, 42, 83, 5, 2), Budget(97, 55, 84, 3, 3, 14, 7)]
    seen = {TRAIN, *cases}
    rng = Random(seed)
    while len(cases) < count:
        case = Budget(rng.randint(60, 175), rng.randint(15, 90), rng.randint(40, 190),
                      rng.randint(0, 18), rng.randint(1, 3), rng.randint(2, 12), rng.randint(5, 28))
        if case not in seen:
            cases.append(case)
            seen.add(case)
    return cases


def compare(folder, seed, count):
    agent, progress = load_checkpoint(folder / "planner.json", **SCOPE)
    restored = agent.budget_action(TRAIN)
    restart_ok = (progress["next_round"] == 2 and progress["before"] == "buy"
                  and progress["after"] == restored == "save" and len(agent.budget_lessons) == 1
                  and asdict(agent.budget_lessons[0]) == progress["evidence"])
    totals = {arm: {"events": 0, "power": 0} for arm in ("off", "on")}
    pairs = {metric: dict(wins=0, ties=0, losses=0) for metric in ("events", "power")}
    controls = Counter(both_affordable=0, event_unreachable=0, violations=0)
    rows = []
    for budget in held_out(seed, count):
        outcomes = {}
        for arm in totals:
            action = agent.budget_action(budget, memory=arm == "on")
            outcome = play_round(budget, action)
            outcomes[arm] = outcome
            totals[arm]["events"] += int(outcome.entered)
            totals[arm]["power"] += outcome.power_day_three
        on, off = outcomes["on"], outcomes["off"]
        for metric, delta in (("events", int(on.entered) - int(off.entered)),
                              ("power", on.power_day_three - off.power_day_three)):
            pairs[metric]["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
        funds = budget.gold + budget.daily_income * budget.deadline
        if budget.gold >= budget.upgrade_cost:
            group = ("both_affordable" if funds >= budget.upgrade_cost + budget.entry_cost else
                     "event_unreachable" if funds < budget.entry_cost else None)
            if group:
                controls[group] += 1
                if on.action != "buy" or off.action != "buy":
                    controls["violations"] += 1
        rows.append({"scenario": asdict(budget), **{arm: asdict(result) for arm, result in outcomes.items()}})
    passed = (restart_ok and totals["on"]["events"] > totals["off"]["events"]
              and totals["on"]["power"] > totals["off"]["power"]
              and controls["both_affordable"] > 0 and controls["event_unreachable"] > 0 and controls["violations"] == 0)
    summary = dict(seed=seed, scenarios=count, restored_decision=restored, restart_verified=restart_ok,
                   totals=totals, paired=pairs, controls=dict(controls), passed=bool(passed))
    atomic_json(folder / "comparison.json", {**summary, "rounds": rows})
    print(json.dumps(summary, indent=2), flush=True)
    return bool(passed)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("run", "learn", "compare"), default="run")
    parser.add_argument("--session", type=Path, help="new session for run/learn, existing session for compare")
    parser.add_argument("--seed", type=int, default=2026, help="held-out scenario generator seed")
    parser.add_argument("--cases", type=int, default=256)
    args = parser.parse_args(argv)
    if not 4 <= args.cases <= 100_000:
        parser.error("--cases must be between 4 and 100000")
    if args.stage == "compare" and args.session is None:
        parser.error("compare requires --session")
    folder = (args.session or SESSIONS / uuid4().hex).resolve()
    if args.stage == "run":
        command = [sys.executable, str(ROOT / "main.py"), "memory-proof"]
        subprocess.run([*command, "learn", "--session", str(folder)], check=True)
        subprocess.run([*command, "compare", "--session", str(folder), "--seed", str(args.seed),
                        "--cases", str(args.cases)], check=True)
        return
    elif args.stage == "learn":
        learn(folder)
    elif not compare(folder, args.seed, args.cases):
        raise SystemExit(1)
    print(f"Session: {folder}", flush=True)
