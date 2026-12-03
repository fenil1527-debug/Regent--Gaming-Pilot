"""Train, evaluate and replay PPO policies on a configured offline game."""

import argparse
import json
from pathlib import Path
from statistics import mean
from uuid import uuid4

from filelock import FileLock, Timeout
import numpy as np

from rl.config import GameConfig, Screen
from rl.envs import environment, evaluate, preflight
from rl.screen import ScreenFault, StopRequested
from rl.stop import stop_signal


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "OSROKBOT/config/rl-cartpole.json"


def publish(folder, model, scores, history):
    """The manifest points only to completed, immutable policy and evaluation files."""
    label = f"step-{model.num_timesteps}-{uuid4().hex[:8]}"
    checkpoint = folder / label
    checkpoint.mkdir()
    model.save(checkpoint / "policy.zip")
    report = {"steps": model.num_timesteps, "seeds": history["baseline"]["seeds"],
              "returns": scores, "mean": mean(scores)}
    (checkpoint / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    best_score = history["best_score"]
    if report["mean"] > mean(history["baseline"]["random"]) and (best_score is None or report["mean"] > best_score):
        history.update(best=label, best_score=report["mean"])
    history.update(latest=label, steps=model.num_timesteps)
    tmp = folder / "state.tmp"
    tmp.write_text(json.dumps(history, indent=2), encoding="utf-8")
    tmp.replace(folder / "state.json")
    print(f"{model.num_timesteps} steps | evaluation mean {report['mean']:.1f} | best {history['best_score']}", flush=True)


def with_recovery(operation):
    for attempt in range(3):
        try:
            return operation()
        except ScreenFault as exc:
            if attempt == 2:
                raise
            print(f"Restarting the screen backend after {exc} (retry {attempt + 1}/2).", flush=True)


def train(cfg, stop, folder, args):
    from stable_baselines3 import PPO

    state_file = folder / "state.json"
    if args.resume != state_file.is_file():
        raise ValueError("Resume requires a saved run. Use a fresh run directory for new training.")
    config = cfg.model_dump(mode="json")
    history = json.loads(state_file.read_text(encoding="utf-8")) if args.resume else {
        "config": config, "latest": None, "best": None, "best_score": None, "steps": 0,
    }
    if GameConfig.model_validate(history["config"]) != cfg:
        raise ValueError("The saved game or training configuration differs from this one.")
    baseline = with_recovery(lambda: preflight(cfg, stop))
    history.setdefault("baseline", baseline)
    target = history["steps"] + args.steps

    def chunk():
        start = history["steps"]
        seed = cfg.train_seed + start
        with environment(cfg, stop, training_seed=seed) as env:
            if history["latest"]:
                model = PPO.load(folder / history["latest"] / "policy.zip", env=env, device=args.device)
                model.set_random_seed(seed % (2**32))
            else:
                policy = "CnnPolicy" if len(env.observation_space.shape) == 3 else "MlpPolicy"
                model = PPO(policy, env, seed=cfg.train_seed, n_steps=cfg.rollout_steps, batch_size=32, device=args.device)
                if args.init_from:
                    source = PPO.load(args.init_from, device="cpu")
                    if source.action_space != model.action_space or source.observation_space != model.observation_space:
                        raise ValueError("Transfer requires matching observation and action spaces.")
                    model.policy.load_state_dict(source.policy.state_dict())
                    history["initialized_from"] = str(args.init_from.resolve())
            model.learn(total_timesteps=min(cfg.checkpoint_steps, target - start), reset_num_timesteps=False)
        # A physical game can have only one driver. Close the collector before opening the evaluator.
        with environment(cfg, stop) as env:
            scores = evaluate(env, lambda obs, info: model.predict(obs, deterministic=True)[0], cfg.evaluation_seeds)
        if stop.is_set():
            raise StopRequested()
        publish(folder, model, scores, history)

    while history["steps"] < target:
        with_recovery(chunk)


def replay(args, cfg, stop, folder):
    from stable_baselines3 import PPO

    state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    if GameConfig.model_validate(state["config"]) != cfg:
        raise ValueError("The saved policy belongs to a different configuration.")
    label = state[args.checkpoint]
    if label is None:
        raise ValueError("No model has beaten the random baseline yet. Use --checkpoint latest to inspect it.")
    model = PPO.load(folder / label / "policy.zip", device=args.device)
    playing = args.command == "play"
    screen = isinstance(cfg.adapter, Screen)
    seeds = [args.seed] if playing else cfg.evaluation_seeds
    surface = None
    try:
        if playing and screen:
            import pygame
            pygame.display.init()
            surface = pygame.display.set_mode((336, 336))
            pygame.display.set_caption("Regent | Pixel policy replay")
            clock = pygame.time.Clock()
        with environment(cfg, stop, render=playing and not screen) as env:
            def act(obs, info):
                if surface is not None:
                    if any(e.type == pygame.QUIT for e in pygame.event.get()):
                        raise StopRequested()
                    image = pygame.surfarray.make_surface(np.swapaxes(env.render(), 0, 1))
                    surface.blit(pygame.transform.scale(image, surface.get_size()), (0, 0))
                    pygame.display.flip()
                    clock.tick(30)
                return model.predict(obs, deterministic=True)[0]
            scores = evaluate(env, act, seeds)
        print(json.dumps({"checkpoint": label, "seeds": seeds, "returns": scores, "mean": mean(scores)}))
    finally:
        if surface is not None:
            pygame.display.quit()


def main(argv):
    parser = argparse.ArgumentParser(prog="regent.ps1 rl", description=__doc__)
    parser.add_argument("command", choices=("check", "train", "evaluate", "play"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--run", type=Path, help="checkpoint directory, required to resume, evaluate or play")
    parser.add_argument("--steps", type=int, default=8192, help="additional training transitions")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-from", type=Path, help="initialize a fresh run from compatible policy weights")
    parser.add_argument("--checkpoint", choices=("latest", "best"), default="best")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--seed", type=int, default=2000033, help="replay world seed")
    args = parser.parse_args(argv)
    cfg = GameConfig.read(args.config)
    if args.command == "train" and (args.steps <= 0 or args.steps % cfg.rollout_steps):
        parser.error("--steps must be a positive multiple of the configured rollout length")
    if args.resume and args.command != "train":
        parser.error("--resume applies to training")
    if args.init_from and (args.resume or args.command != "train" or not args.init_from.is_file()):
        parser.error("--init-from requires an existing policy file and a new training run")
    needs_saved = args.resume or args.command in ("evaluate", "play")
    if needs_saved and (not args.run or not (args.run / "state.json").is_file()):
        parser.error("Provide --run pointing to an existing checkpoint directory")
    folder = (args.run or ROOT / ".regent-sessions" / f"rl-{uuid4().hex}").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {folder}", flush=True)
    try:
        with stop_signal(folder, isinstance(cfg.adapter, Screen)) as stop:
            if args.command == "check":
                print(json.dumps(with_recovery(lambda: preflight(cfg, stop)), indent=2))
                return
            import torch
            if args.device == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA was requested but is unavailable in this PyTorch installation.")
            torch.set_num_threads(1)
            if args.command == "train":
                with FileLock(folder / "train.lock", timeout=0):
                    train(cfg, stop, folder, args)
            else:
                replay(args, cfg, stop, folder)
    except (StopRequested, KeyboardInterrupt):
        raise SystemExit("Stopped. The last published checkpoint is available for resume.")
    except Timeout:
        parser.exit(1, "Another trainer is using this run directory.\n")
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
