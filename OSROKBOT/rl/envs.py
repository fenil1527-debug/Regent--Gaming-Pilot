from contextlib import contextmanager
import math

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from rl.config import Native, resolve
from rl.screen import ScreenEnv, StopRequested


class TrainingSeeds(gym.Wrapper):
    def __init__(self, env, seed):
        super().__init__(env)
        self.generator = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        # SB3 may supply its own seed at learn() startup. Keep world selection in the training partition.
        world_seed = int(self.generator.integers(0, 1_000_000))
        return self.env.reset(seed=world_seed, options=options)


class Guard(gym.Wrapper):
    def __init__(self, env, stop):
        super().__init__(env)
        self.stop = stop

    def step(self, action):
        if self.stop.is_set():
            raise StopRequested()
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not math.isfinite(float(reward)):
            raise ValueError("Environment produced a nonfinite reward")
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        if self.stop.is_set():
            raise StopRequested()
        return self.env.reset(**kwargs)


@contextmanager
def environment(cfg, stop, *, training_seed=None, render=False):
    if isinstance(cfg.adapter, Native):
        atari = cfg.adapter.preprocessing == "atari"
        options = {"frameskip": 1} if atari else {}
        env = gym.make(cfg.adapter.game, render_mode="human" if render else None, **options)
        if atari:
            env = gym.wrappers.FrameStackObservation(gym.wrappers.AtariPreprocessing(env, frame_skip=4), 4)
    else:
        env = gym.wrappers.FrameStackObservation(ScreenEnv(cfg.adapter, stop), 4)
    try:
        if not isinstance(env.action_space, gym.spaces.Discrete) or not isinstance(env.observation_space, gym.spaces.Box):
            raise ValueError("This trainer supports a discrete action space and Box observations.")
        if training_seed is not None:
            env = TrainingSeeds(env, training_seed)
        env = Guard(gym.wrappers.TimeLimit(env, max_episode_steps=cfg.max_episode_steps), stop)
        yield env
    finally:
        env.close()


def evaluate(env, policy, seeds):
    scores = []
    for seed in seeds:
        observation, info = env.reset(seed=seed)
        env.action_space.seed(seed)
        total = 0.0
        while True:
            action = policy(observation, info)
            observation, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        scores.append(total)
    return scores


def preflight(cfg, stop):
    reference = resolve(cfg.reference_policy)
    with environment(cfg, stop) as env:
        check_env(env.unwrapped, skip_render_check=True)
        random = evaluate(env, lambda obs, info: env.action_space.sample(), cfg.evaluation_seeds)
        scripted = evaluate(env, reference, cfg.evaluation_seeds)
    gap = float(np.mean(scripted) - np.mean(random))
    if gap <= cfg.minimum_reference_advantage:
        raise ValueError(f"Reward sanity check failed: scripted minus random mean return is {gap:.2f}.")
    return {"seeds": cfg.evaluation_seeds, "random": random, "scripted": scripted}
