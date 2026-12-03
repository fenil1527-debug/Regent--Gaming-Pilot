"""Offline pixel backend and a state-based reference controller for reward checks."""

import gymnasium as gym


def reference(observation, info):
    state = info.get("reference_state", observation)
    return int(state[2] + 0.2 * state[3] > 0)


class PixelCartPole:
    actions = ("left", "right")

    def __init__(self):
        self.game = gym.make("CartPole-v1", render_mode="rgb_array")

    def reset(self, seed):
        state, _ = self.game.reset(seed=seed)
        return {"reference_state": state}

    def ready(self):
        return True  # The game instance is owned by this process.

    def press(self, action):
        self.transition = self.game.step(self.actions.index(action))

    def capture(self):
        return self.game.render()

    def outcome(self, previous, current):
        state, reward, terminated, truncated, _ = self.transition
        return reward, terminated, truncated, {"reference_state": state}

    def close(self):
        self.game.close()
