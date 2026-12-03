"""Run a finite, resumable background session in Regent's local strategy game."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
from uuid import uuid4

from filelock import FileLock

from evaluation.benchmark_runner import TRAINING, run_episode
from learning.checkpoint import load_checkpoint, save_checkpoint
from learning.hybrid_agent import Policy, StrategyPolicy


SESSIONS = Path(__file__).resolve().parents[1] / ".regent-sessions"
SCOPE = {"game": "regent-sandbox", "version": "0.1"}


def play(folder: Path, episodes: int | None, seed: int | None, *, live=False, resume=False, delay=None):
    checkpoint = folder / "planner.json"
    log_path = folder / "events.jsonl"
    with FileLock(folder / "planner.lock", timeout=0):
        if resume:
            agent, progress = load_checkpoint(checkpoint, **SCOPE)
            if progress.get("kind") != "autoplay" or (seed is not None and seed != progress["seed"]):
                raise ValueError("Autoplay session or seed does not match.")
            if log_path.stat().st_size < progress["log_bytes"]:
                raise ValueError("Session log is shorter than its committed checkpoint.")
        else:
            seed = 17 if seed is None else seed
            agent = StrategyPolicy(Policy.HYBRID, seed, **SCOPE)
            progress = dict(kind="autoplay", seed=seed, target=10, next_round=1, steps=0, completed=0, log_bytes=0)
        target = progress["target"] if episodes is None else episodes
        if not 1 <= target <= 1000 or target < progress["next_round"] - 1:
            raise ValueError("Episode target must include all completed rounds and be between 1 and 1000.")
        target_changed = target != progress["target"]
        progress["target"] = target
        stop = folder / "stop"
        with log_path.open("r+b" if resume else "xb") as log:
            log.seek(progress["log_bytes"])
            log.truncate()
            if not resume or target_changed:
                save_checkpoint(checkpoint, agent, progress)

            def record(event, **fields):
                log.write((json.dumps({"event": event, **fields}) + "\n").encode())
                log.flush()

            def observe(tick, action, fraction, success):
                progress["steps"] += 1
                record("action", tick=tick, action=action, progress=fraction, success=success)
                if live:
                    outcome = "accepted" if success else "failed"
                    print(f"  {tick:2}   {action.replace('_', ' '):16} {outcome:9}   {fraction:5.0%}", flush=True)
                sleep(delay if delay is not None else (0.8 if live else 0.1))

            for number in range(progress["next_round"], target + 1):
                if stop.exists():
                    break
                scenario = TRAINING[(number - 1) % len(TRAINING)]
                record("episode_started", episode=number, scenario=scenario.name)
                if live:
                    print(f"\nEpisode {number}/{target}   {scenario.name.title()}", flush=True)
                result = run_episode(agent, scenario, progress["seed"] + number - 1, training=True, on_step=observe)
                progress["completed"] += int(result.completed)
                record("episode_finished", episode=number, objective_met=result.completed)
                os.fsync(log.fileno())
                progress.update(next_round=number + 1, log_bytes=log.tell())
                save_checkpoint(checkpoint, agent, progress)
                if live:
                    print("Objective met." if result.completed else "Objective missed.", flush=True)
            record("session_finished", objectives_met=progress["completed"], actions=progress["steps"], stopped=stop.exists())
            if live:
                print(f'Finished with {progress["completed"]} objectives met in {progress["steps"]} actions.', flush=True)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--session", type=Path, help="create a new session at this path")
    paths.add_argument("--resume", type=Path, help="continue an existing session")
    parser.add_argument("--episodes", type=int, help="total round target, including finished rounds")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--live", action="store_true", help="watch decisions in this terminal")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.episodes is not None and not 1 <= args.episodes <= 1000:
        parser.error("--episodes must be between 1 and 1000")
    folder = (args.resume or args.session or (SESSIONS / uuid4().hex)).resolve()
    if args.resume:
        if not (folder / "planner.json").is_file():
            parser.error("No planner checkpoint in the requested session.")
        if (folder / "stop").exists():
            parser.error("Remove the session's stop file before resuming.")
    elif not args.worker:
        folder.mkdir(parents=True, exist_ok=False)
    if args.live or args.worker:
        if args.live:
            print(f"Session log: {folder / 'events.jsonl'}", flush=True)
        play(folder, args.episodes, args.seed, live=args.live, resume=bool(args.resume))
        return
    command = [sys.executable, __file__, "--worker", "--resume" if args.resume else "--session", str(folder)]
    for flag, value in (("--episodes", args.episodes), ("--seed", args.seed)):
        if value is not None:
            command.extend([flag, str(value)])
    with (folder / "worker.log").open("a", encoding="utf-8") as output:
        subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    print(f"Local simulator session: {folder}")
    print("Follow events.jsonl for progress. Create a file named stop to finish after the current round.")


if __name__ == "__main__":
    main(sys.argv[1:])
